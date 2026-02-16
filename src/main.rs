// The most atomic way to train and inference a GPT in pure, dependency-free Python.
// This file is the complete algorithm.
// Everything else is just efficiency.
// Original by @karpathy

// Rust edition of MicroGPT by @d-lite (https://x.com/@danielolabemiwo)

use ndarray::Array2;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_distr::weighted::WeightedIndex;
use rand_distr::{Distribution, Normal};
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::rc::Rc;
use std::{f64, fs};

fn main() {
    let mut rng = StdRng::seed_from_u64(42);

    println!("MicroGPT by Daniel Olabemiwo");

    if !Path::new("input.txt").exists() {
        let url = "https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt";
        let input_data = reqwest::blocking::get(url)
            .expect("Failed to download file")
            .text()
            .expect("Failed to write file");

        fs::write("input.txt", input_data).expect("Failed to write to file");
    };

    let file_content = fs::read_to_string("input.txt").expect("Failed to read from file");
    let mut docs: Vec<String> = file_content
        .trim()
        .split('\n')
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();

    docs.shuffle(&mut rng);
    println!("num docs: {}", docs.len());

    // Let there be a Tokenizer to translate strings to discrete symbols and back i.e build vocabularies
    // I can either use a Btree or a hashset, but btree sorts internally:
    // https://www.reddit.com/r/rust/comments/185jzvc/should_i_use_vec_hashmap_or_btreemap/ | https://doc.rust-lang.org/std/collections/index.html
    let uchars: Vec<char> = {
        let mut char_set: BTreeSet<char> = BTreeSet::new();
        for doc in &docs {
            for ch in doc.chars() {
                char_set.insert(ch);
            }
        }
        char_set.into_iter().collect()
    };

    let bos = uchars.len();
    let vocab_size = bos + 1; // +1 vfor bos itself
    println!("vocab size: {}", vocab_size);

    // Test autograd
    let a = Value::from_data(2.0);
    let b = Value::from_data(3.0);
    let c = a.add(&b);
    let d = c.mul(&a);
    d.backward();

    println!("c.data = {}", *c.data.borrow());
    println!("d.data = {}", *d.data.borrow());
    println!("a.grad = {}", a.grad.borrow());
    println!("b.grad = {}", b.grad.borrow());
    println!("c.grad = {}", c.grad.borrow());

    let config = ModelConfig {
        // model configuration
        n_embd: 16,
        n_head: 4,
        n_layer: 1,
        block_size: 16,
        vocab_size,
    };

    // Initialize model parameters
    let mut state_dict: HashMap<String, Array2<Rc<Value>>> = HashMap::new();
    let std = 0.08;

    state_dict.insert(
        "wte".to_string(),
        matrix(config.vocab_size, config.n_embd, std, &mut rng),
    );
    state_dict.insert(
        "wpe".to_string(),
        matrix(config.block_size, config.n_embd, std, &mut rng),
    );
    state_dict.insert(
        "lm_head".to_string(),
        matrix(config.vocab_size, config.n_embd, std, &mut rng),
    );

    for i in 0..config.n_layer {
        state_dict.insert(
            format!("layer{}.attn_wq", i),
            matrix(config.n_embd, config.n_embd, std, &mut rng),
        );
        state_dict.insert(
            format!("layer{}.attn_wk", i),
            matrix(config.n_embd, config.n_embd, std, &mut rng),
        );
        state_dict.insert(
            format!("layer{}.attn_wv", i),
            matrix(config.n_embd, config.n_embd, std, &mut rng),
        );
        state_dict.insert(
            format!("layer{}.attn_wo", i),
            matrix(config.n_embd, config.n_embd, std, &mut rng),
        );
        state_dict.insert(
            format!("layer{}.mlp_fc1", i),
            matrix(4 * config.n_embd, config.n_embd, std, &mut rng),
        );
        state_dict.insert(
            format!("layer{}.mlp_fc2", i),
            matrix(config.n_embd, 4 * config.n_embd, std, &mut rng),
        );
    }

    let params: Vec<Rc<Value>> = state_dict
        .values()
        .flat_map(|mat| mat.iter().cloned())
        .collect();

    println!("num params: {}", params.len());

    // Initialize Adam optimizer
    let mut optimizer = AdamOptimizer::new(
        params.len(),
        0.01, // learning_rate
        0.85, // beta1
        0.99, // beta2
        1e-8, // eps
    );

    let num_steps = 1000;
    println!("\n--- Training ---");

    for step in 0..num_steps {
        // Take single document, tokenize it
        let doc = &docs[step % docs.len()];
        let mut tokens = vec![bos];
        tokens.extend(
            doc.chars()
                .map(|ch| uchars.iter().position(|&c| c == ch).unwrap()),
        );
        tokens.push(bos);

        let n = std::cmp::min(config.block_size, tokens.len() - 1);

        // Forward pass
        let mut keys: Vec<Vec<Vec<Rc<Value>>>> = vec![Vec::new(); config.n_layer];
        let mut values: Vec<Vec<Vec<Rc<Value>>>> = vec![Vec::new(); config.n_layer];
        let mut losses = Vec::new();

        for pos_id in 0..n {
            let token_id = tokens[pos_id];
            let target_id = tokens[pos_id + 1];

            let logits = gpt(
                token_id,
                pos_id,
                &mut keys,
                &mut values,
                &state_dict,
                &config,
            );
            let probs = softmax(&logits);
            let loss_t = probs[target_id].log(std::f64::consts::E).neg();
            losses.push(loss_t);
        }

        // Average loss
        let n_val = Value::from_data(n as f64);
        let mut loss = Value::from_data(0.0);
        for l in &losses {
            loss = loss.add(l);
        }
        loss = loss.div(&n_val);

        // Backward pass
        loss.backward();

        // Optimizer step
        optimizer.step_update(&params, num_steps);

        if (step + 1) % 100 == 0 || step == 0 {
            println!(
                "step {:4} / {:4} | loss {:.4}",
                step + 1,
                num_steps,
                *loss.data.borrow()
            );
        }
    }

    println!("\nTraining complete!");

    let temperature = 0.5;
    inference(
        20, // num_samples
        temperature,
        &state_dict,
        &config,
        bos,
        &uchars,
        &mut rng,
    );
}

struct Value {
    data: RefCell<f64>, // scalar value of this node calculated during forward pass
    grad: RefCell<f64>, // derivative of the loss w.r.t. this node, calculated in backward pass
    children: Vec<Rc<Value>>, // children of this node in the computation graph
    local_grads: Vec<f64>, // local derivative of this node w.r.t. its children
}

impl Value {
    fn new(data: f64, children: Vec<Rc<Value>>, local_grads: Vec<f64>) -> Self {
        Value {
            data: RefCell::new(data),
            grad: RefCell::new(0.00),
            children,
            local_grads,
        }
    }

    fn add(self: &Rc<Self>, other: &Rc<Value>) -> Rc<Value> {
        Rc::new(Value::new(
            *self.data.borrow() + *other.data.borrow(),
            vec![Rc::clone(self), Rc::clone(other)],
            vec![1.0, 1.0],
        ))
    }

    fn mul(self: &Rc<Self>, other: &Rc<Value>) -> Rc<Value> {
        Rc::new(Value::new(
            *self.data.borrow() * *other.data.borrow(),
            vec![Rc::clone(self), Rc::clone(other)],
            vec![*other.data.borrow(), *self.data.borrow()],
        ))
    }

    fn pow(self: &Rc<Self>, exponent: f64) -> Rc<Value> {
        let data = *self.data.borrow();
        Rc::new(Value::new(
            data.powf(exponent),
            vec![Rc::clone(self)],
            vec![exponent * data.powf(exponent - 1.0)],
        ))
    }

    fn log(self: &Rc<Self>, base: f64) -> Rc<Value> {
        let data = *self.data.borrow();
        Rc::new(Value::new(
            data.log(base),
            vec![Rc::clone(&self)],
            vec![1.0 / (data * base.ln())],
        ))
    }

    fn exp(self: &Rc<Self>, base: f64) -> Rc<Value> {
        let data = *self.data.borrow();
        Rc::new(Value::new(
            base.powf(data),
            vec![Rc::clone(self)],
            vec![base.powf(data) * base.ln()],
        ))
    }

    fn relu(self: &Rc<Self>) -> Rc<Value> {
        // rectified linear unit
        let data = *self.data.borrow();
        Rc::new(Value::new(
            if data > 0.0 { data } else { 0.0 },
            vec![Rc::clone(self)],
            vec![if data > 0.0 { 1.0 } else { 0.0 }],
        ))
    }

    fn exp_e(self: &Rc<Self>) -> Rc<Value> {
        let data = *self.data.borrow();
        let result = data.exp();
        Rc::new(Value::new(result, vec![Rc::clone(self)], vec![result]))
    }

    fn from_data(data: f64) -> Rc<Self> {
        Rc::new(Value::new(data, vec![], vec![]))
    }

    fn neg(self: &Rc<Self>) -> Rc<Value> {
        self.mul(&Value::from_data(-1.0))
    }

    fn sub(self: &Rc<Self>, other: &Rc<Value>) -> Rc<Value> {
        self.add(&other.neg())
    }

    fn div(self: &Rc<Self>, other: &Rc<Value>) -> Rc<Value> {
        self.mul(&other.pow(-1.0))
    }

    fn backward(self: &Rc<Self>) {
        let mut topo = Vec::new();
        let mut visited = HashSet::new();

        fn build_topo(
            v: &Rc<Value>,
            visited: &mut HashSet<*const Value>,
            topo: &mut Vec<Rc<Value>>,
        ) {
            let ptr = Rc::as_ptr(v);
            if !visited.contains(&ptr) {
                visited.insert(ptr);
                for child in &v.children {
                    build_topo(child, visited, topo);
                }
                topo.push(Rc::clone(v));
            }
        }

        build_topo(self, &mut visited, &mut topo);

        *self.grad.borrow_mut() = 1.0;

        for v in topo.iter().rev() {
            let v_grad = *v.grad.borrow();
            for (child, local_grad) in v.children.iter().zip(v.local_grads.iter()) {
                *child.grad.borrow_mut() += local_grad * v_grad;
            }
        }
    }
}

struct ModelConfig {
    n_embd: usize,     // embedding dimension
    n_head: usize,     // number of attention heads
    n_layer: usize,    // number of layers
    block_size: usize, // maximum sequence length
    vocab_size: usize, //
}

impl ModelConfig {
    fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }
}

type Parameters = Array2<Rc<Value>>;

struct TransformerLayer {
    attn_wq: Parameters, // Query weights
    attn_wk: Parameters, // Key weights
    attn_wv: Parameters, // Value weights
    attn_wo: Parameters, // Output weights
    mlp_fc1: Parameters, // MLP first layer
    mlp_fc2: Parameters, // MLP second layer
}

impl TransformerLayer {
    fn new(config: &ModelConfig, rng: &mut StdRng) -> Self {
        let std = 0.08;

        TransformerLayer {
            attn_wq: init_params(config.n_embd, config.n_embd, std, rng),
            attn_wk: init_params(config.n_embd, config.n_embd, std, rng),
            attn_wv: init_params(config.n_embd, config.n_embd, std, rng),
            attn_wo: init_params(config.n_embd, config.n_embd, std, rng),
            mlp_fc1: init_params(config.n_embd, 4 * config.n_embd, std, rng),
            mlp_fc2: init_params(4 * config.n_embd, config.n_embd, std, rng),
        }
    }

    fn parameters(&self) -> Vec<Rc<Value>> {
        let mut params = Vec::new();
        params.extend(self.attn_wq.iter().cloned());
        params.extend(self.attn_wk.iter().cloned());
        params.extend(self.attn_wv.iter().cloned());
        params.extend(self.attn_wo.iter().cloned());
        params.extend(self.mlp_fc1.iter().cloned());
        params.extend(self.mlp_fc2.iter().cloned());
        params
    }
}

struct Model {
    config: ModelConfig,
    wte: Parameters, // Token embeddings
    wpe: Parameters, // Position embeddings
    layers: Vec<TransformerLayer>,
    lm_head: Parameters, // Language model head
}

impl Model {
    fn new(config: ModelConfig, rng: &mut StdRng) -> Self {
        let std = 0.08;

        // Create all transformer layers
        let layers = (0..config.n_layer)
            .map(|_| TransformerLayer::new(&config, rng))
            .collect();

        Model {
            wte: init_params(config.vocab_size, config.n_embd, std, rng),
            wpe: init_params(config.block_size, config.n_embd, std, rng),
            layers,
            lm_head: init_params(config.vocab_size, config.n_embd, std, rng),
            config,
        }
    }

    fn parameters(&self) -> Vec<Rc<Value>> {
        let mut params = Vec::new();
        params.extend(self.wte.iter().cloned());
        params.extend(self.wpe.iter().cloned());
        for layer in &self.layers {
            params.extend(layer.parameters());
        }

        params.extend(self.lm_head.iter().cloned());
        params
    }
}

fn init_params(rows: usize, cols: usize, std: f64, rng: &mut StdRng) -> Parameters {
    let normal = Normal::new(0.0, std).unwrap();

    Array2::from_shape_fn((rows, cols), |_| {
        let val: f64 = normal.sample(rng);
        Value::from_data(val)
    })
}

//  helper function for creating a matrix
fn matrix(nout: usize, nin: usize, std: f64, rng: &mut StdRng) -> Array2<Rc<Value>> {
    use rand_distr::{Distribution, Normal};
    let normal = Normal::new(0.0, std).unwrap();

    Array2::from_shape_fn((nout, nin), |_| {
        let val: f64 = normal.sample(rng);
        Value::from_data(val)
    })
}

fn linear(x: &[Rc<Value>], w: &Array2<Rc<Value>>) -> Vec<Rc<Value>> {
    let mut result = Vec::new();

    for row in w.rows() {
        let mut sum = Value::from_data(0.0);

        for (wi, xi) in row.iter().zip(x.iter()) {
            sum = sum.add(&wi.mul(xi));
        }
        result.push(sum);
    }
    result
}

// Softmax: convert logits to probabilities
fn softmax(logits: &[Rc<Value>]) -> Vec<Rc<Value>> {
    // Find max for numerical stability
    let max_val = logits
        .iter()
        .map(|val| *val.data.borrow())
        .fold(f64::NEG_INFINITY, f64::max);

    // Compute exp(x - max)
    let exps: Vec<Rc<Value>> = logits
        .iter()
        .map(|val| val.sub(&Value::from_data(max_val)).exp_e())
        .collect();

    // Sum of exps
    let mut total = Value::from_data(0.0);
    for e in &exps {
        total = total.add(e);
    }

    // Normalize
    exps.iter().map(|e| e.div(&total)).collect()
}

// RMSNorm: Root Mean Square Layer Normalization
fn rmsnorm(x: &[Rc<Value>]) -> Vec<Rc<Value>> {
    // Compute mean square
    let mut ms = Value::from_data(0.0);
    for xi in x {
        ms = ms.add(&xi.mul(xi));
    }
    let len = Value::from_data(x.len() as f64);
    ms = ms.div(&len);

    // Compute scale: (ms + epsilon)^(-0.5)
    let epsilon = Value::from_data(1e-5);
    let scale = ms.add(&epsilon).pow(-0.5);

    // Scale each element
    x.iter().map(|xi| xi.mul(&scale)).collect()
}

fn gpt(
    token_id: usize,
    pos_id: usize,
    keys: &mut Vec<Vec<Vec<Rc<Value>>>>,
    values: &mut Vec<Vec<Vec<Rc<Value>>>>,
    state_dict: &HashMap<String, Array2<Rc<Value>>>,
    config: &ModelConfig,
) -> Vec<Rc<Value>> {
    let tok_emb: Vec<Rc<Value>> = state_dict["wte"].row(token_id).iter().cloned().collect();
    let pos_emb: Vec<Rc<Value>> = state_dict["wpe"].row(pos_id).iter().cloned().collect();

    // Joint token and position embedding
    let mut x: Vec<Rc<Value>> = tok_emb
        .iter()
        .zip(pos_emb.iter())
        .map(|(t, p)| t.add(p))
        .collect();

    x = rmsnorm(&x);

    for li in 0..config.n_layer {
        // Multi-head attention block
        let x_residual = x.clone();
        x = rmsnorm(&x);

        let q = linear(&x, &state_dict[&format!("layer{}.attn_wq", li)]);
        let k = linear(&x, &state_dict[&format!("layer{}.attn_wk", li)]);
        let v = linear(&x, &state_dict[&format!("layer{}.attn_wv", li)]);

        keys[li].push(k.clone());
        values[li].push(v.clone());

        let mut x_attn = Vec::new();

        for h in 0..config.n_head {
            let hs = h * config.head_dim();
            let he = hs + config.head_dim();

            // Extract head-specific queries, keys, values
            let q_h = &q[hs..he];
            let k_h: Vec<Vec<Rc<Value>>> = keys[li].iter().map(|ki| ki[hs..he].to_vec()).collect();
            let v_h: Vec<Vec<Rc<Value>>> =
                values[li].iter().map(|vi| vi[hs..he].to_vec()).collect();

            // Compute attention logits
            let scale = Value::from_data((config.head_dim() as f64).sqrt());
            let mut attn_logits = Vec::new();

            for t in 0..k_h.len() {
                let mut logit = Value::from_data(0.0);
                for j in 0..config.head_dim() {
                    logit = logit.add(&q_h[j].mul(&k_h[t][j]));
                }
                attn_logits.push(logit.div(&scale));
            }

            // Apply softmax to get attention weights
            let attn_weights = softmax(&attn_logits);

            // Compute weighted sum of values
            for j in 0..config.head_dim() {
                let mut head_out = Value::from_data(0.0);
                for t in 0..v_h.len() {
                    head_out = head_out.add(&attn_weights[t].mul(&v_h[t][j]));
                }
                x_attn.push(head_out);
            }
        }

        x = linear(&x_attn, &state_dict[&format!("layer{}.attn_wo", li)]);
        x = x
            .iter()
            .zip(x_residual.iter())
            .map(|(a, b)| a.add(b))
            .collect();

        // 2) MLP block
        let x_residual = x.clone();
        x = rmsnorm(&x);
        x = linear(&x, &state_dict[&format!("layer{}.mlp_fc1", li)]);
        x = x.iter().map(|xi| xi.relu()).collect();
        x = linear(&x, &state_dict[&format!("layer{}.mlp_fc2", li)]);
        x = x
            .iter()
            .zip(x_residual.iter())
            .map(|(a, b)| a.add(b))
            .collect();
    }

    let logits = linear(&x, &state_dict["lm_head"]);
    logits
}

struct AdamOptimizer {
    learning_rate: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    m: Vec<f64>, // First moment buffer
    v: Vec<f64>, // Second moment buffer
    step: usize,
}

impl AdamOptimizer {
    fn new(num_params: usize, learning_rate: f64, beta1: f64, beta2: f64, eps: f64) -> Self {
        AdamOptimizer {
            learning_rate,
            beta1,
            beta2,
            eps,
            m: vec![0.0; num_params],
            v: vec![0.0; num_params],
            step: 0,
        }
    }

    fn step_update(&mut self, params: &[Rc<Value>], num_steps: usize) {
        self.step += 1;

        // Linear learning rate decay
        let lr_t = self.learning_rate * (1.0 - (self.step as f64) / (num_steps as f64));

        for (i, p) in params.iter().enumerate() {
            let grad = *p.grad.borrow();

            // Update first moment (exponential moving average of gradients)
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * grad;

            // Update second moment (exponential moving average of squared gradients)
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * grad * grad;

            // Bias correction
            let m_hat = self.m[i] / (1.0 - self.beta1.powi(self.step as i32));
            let v_hat = self.v[i] / (1.0 - self.beta2.powi(self.step as i32));

            // Update parameter
            *p.data.borrow_mut() -= lr_t * m_hat / (v_hat.sqrt() + self.eps);

            // Zero gradient
            *p.grad.borrow_mut() = 0.0;
        }
    }

    fn zero_grad(&self, params: &[Rc<Value>]) {
        for p in params {
            *p.grad.borrow_mut() = 0.0;
        }
    }
}

fn inference(
    num_samples: usize,
    temperature: f64,
    state_dict: &HashMap<String, Array2<Rc<Value>>>,
    config: &ModelConfig,
    bos: usize,
    uchars: &[char],
    rng: &mut StdRng,
) {
    println!("\n--- inference (new, hallucinated names) ---");
    for sample_idx in 0..num_samples {
        let mut keys: Vec<Vec<Vec<Rc<Value>>>> = vec![Vec::new(); config.n_layer];
        let mut values: Vec<Vec<Vec<Rc<Value>>>> = vec![Vec::new(); config.n_layer];
        let mut token_id = bos;
        let mut sample = Vec::new();

        for pos_id in 0..config.block_size {
            // Forward pass
            let logits = gpt(token_id, pos_id, &mut keys, &mut values, state_dict, config);

            // Apply temperature and softmax
            let scaled_logits: Vec<Rc<Value>> = logits
                .iter()
                .map(|l| l.div(&Value::from_data(temperature)))
                .collect();
            let probs = softmax(&scaled_logits);

            // Sample from the probability distribution
            let weights: Vec<f64> = probs.iter().map(|p| *p.data.borrow()).collect();
            token_id = sample_token(&weights, rng);

            // Break if BOS token is generated
            if token_id == bos {
                break;
            }

            sample.push(uchars[token_id]);
        }

        let sample_str: String = sample.iter().collect();
        println!("sample {:2}: {}", sample_idx + 1, sample_str);
    }
}

fn sample_token(weights: &[f64], rng: &mut StdRng) -> usize {
    let dist = WeightedIndex::new(weights).unwrap();
    dist.sample(rng)
}

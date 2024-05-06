use std::{fs::File, io::BufReader};

use idxreader::IdxReader;
use rand::distributions::Distribution;

const TRAIN_IMG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/dataset/train-images.idx3-ubyte"
);
const TRAIN_LABEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/dataset/train-labels.idx1-ubyte"
);
const TEST_IMG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/dataset/t10k-images.idx3-ubyte"
);
const TEST_LABEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/dataset/t10k-labels.idx1-ubyte"
);
// What works
// - The gradient through softmax is correct
// - The gradient norm does add up as the gradient is backpropagated without being committed.
// - The gradient seems to not die out immediately.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut train_reader = BufReader::new(File::open(TRAIN_IMG)?);
    let mut train_label_reader = File::open(TRAIN_LABEL)?;
    let mut train_data = IdxReader::new(&mut train_reader).unwrap();
    let mut train_label = IdxReader::new(&mut train_label_reader).unwrap();

    let mut buf = vec![0; train_data.item_size()];
    let mut network = Network::new();
    let mut learning_rate = 0.003;
    let min_leraning_rate = 0.0001;
    let batch_size = 100;
    let train_size = train_data.dimensions()[0];
    let mut error = 1.0;
    let mut grad_norm;

    let mut epoch = 0;
    while error > 0.1 {
        error = 0.0;
        grad_norm = 0.0;
        for _ in 0..(train_size / batch_size) {
            for _ in 0..batch_size {
                train_data.next_in(&mut buf).unwrap()?;
                let mut label_buf = [0];
                train_label.next_in(&mut label_buf).unwrap()?;

                let result = network.forward(&buf);
                error += binary_cross_entropy_error(*result, label_buf[0].into());
                let mut grad = binary_cross_entropy_grad(result, label_buf[0].into());
                grad.iter_mut().for_each(|x| *x *= learning_rate);

                network.backprop(&grad);
            }
            grad_norm += network.grad_norm();
            network.commit_grad();
        }
        error /= train_size as f32;
        println!(
            "Error: {}; Grad norm: {}",
            error,
            grad_norm * batch_size as f32 / train_size as f32
        );
        train_data.reset()?;
        train_label.reset()?;
    }

    let test_reader = BufReader::new(File::open(TEST_IMG)?);
    let test_label_reader = File::open(TEST_LABEL)?;
    let mut test_data = IdxReader::new(test_reader).unwrap();
    let mut test_label = IdxReader::new(test_label_reader).unwrap();

    let count = test_data.dimensions()[0];

    for _ in 0..count {
        test_data.next_in(&mut buf).unwrap()?;
        let mut label = [0];
        test_label.next_in(&mut label).unwrap()?;

        let result = network.forward(&buf);

        let error = binary_cross_entropy_error(*result, label[0].into());
        println!(
            "Predicted: {}; Actual: {}; Error: {};",
            result
                .iter()
                .position(|&x| x
                    == *result
                        .iter()
                        .max_by(|a, b| a.partial_cmp(b).unwrap())
                        .unwrap())
                .unwrap(),
            label[0],
            error
        );
    }

    Ok(())
}

#[derive(Debug)]
struct Network {
    layer1: Layer<784, 16>,
    layer2: Layer<16, 16>,
    layer3: Layer<16, 10>,
    softmax: SoftMax<10>,
}

impl Network {
    fn new() -> Self {
        Self {
            layer1: Layer::new(),
            layer2: Layer::new(),
            layer3: Layer::new(),
            softmax: SoftMax::new(),
        }
    }

    fn forward(&mut self, input: &[u8]) -> &[f32; 10] {
        let input: [f32; 784] = input
            .iter()
            .map(|&x| x as f32 / 255.0)
            .collect::<Vec<f32>>()
            .try_into()
            .expect("Invalid input length");

        let output1 = self.layer1.pass_trough(input);
        let output2 = self.layer2.pass_trough(output1);
        let output3 = self.layer3.pass_trough(output2);
        self.softmax.pass_trough(output3)
    }

    fn backprop(&mut self, grad: &[f32; 10]) {
        let grad = self.softmax.backprop(grad);
        let grad = self.layer3.backprop(&grad);
        let grad = self.layer2.backprop(&grad);
        self.layer1.backprop(&grad);
    }

    fn commit_grad(&mut self) {
        self.softmax.commit_grad();
        self.layer3.commit_grad();
        self.layer2.commit_grad();
        self.layer1.commit_grad();
    }

    fn grad_norm(&self) -> f32 {
        (self.softmax.grad_norm_squared()
            + self.layer3.grad_norm_squared()
            + self.layer2.grad_norm_squared()
            + self.layer1.grad_norm_squared())
        .sqrt()
    }
}

#[derive(Debug)]
pub struct Layer<const IN: usize, const OUT: usize> {
    weights: Box<[[f32; IN]; OUT]>,
    weights_grad: Box<[[f32; IN]; OUT]>,
    bias: [f32; OUT],
    bias_grad: [f32; OUT],
    last_activation: [f32; IN],
    current_pre_activation: [f32; OUT],
}

impl<const IN: usize, const OUT: usize> Layer<IN, OUT> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn pass_trough(&mut self, input: [f32; IN]) -> [f32; OUT] {
        self.last_activation = input;
        self.weights
            .iter()
            .zip(self.bias.iter())
            .enumerate()
            .map(|(i, (w_row, b))| {
                let pre_activation = w_row
                    .iter()
                    .zip(input.iter())
                    .map(|(&w, &x)| w * x)
                    .sum::<f32>()
                    + b;
                self.current_pre_activation[i] = pre_activation;
                pre_activation.max(0.)
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    }

    pub fn backprop(&mut self, grad: &[f32; OUT]) -> [f32; IN] {
        let pre_activation_grad: [f32; OUT] = grad
            .iter()
            .zip(self.current_pre_activation.iter())
            .map(|(grad, pre_a)| (*pre_a > 0.) as u32 as f32 * grad)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        self.bias_grad
            .iter_mut()
            .zip(pre_activation_grad.iter())
            .for_each(|(b, g)| {
                *b += *g;
            });

        self.weights_grad
            .iter_mut()
            .zip(pre_activation_grad.iter())
            .for_each(|(w_row, g)| {
                w_row
                    .iter_mut()
                    .zip(self.last_activation.iter())
                    .for_each(|(w, x)| {
                        *w += g * x;
                    });
            });

        self.weights.iter()
            .zip(pre_activation_grad.iter())
            .fold([0.0; IN], |mut acc, (w_row, g)| {
            w_row
                .iter()
                .zip(acc.iter_mut())
                .for_each(|(w, a)| {
                    *a += w * g;
                });
            acc
        })
    }

    pub fn commit_grad(&mut self) {
        self.bias
            .iter_mut()
            .zip(self.bias_grad.iter())
            .for_each(|(b, g)| {
                *b -= g;
            });

        self.bias_grad.iter_mut().for_each(|b| *b = 0.0);

        self.weights
            .iter_mut()
            .zip(self.weights_grad.iter())
            .for_each(|(w_row, w_grad)| {
                w_row.iter_mut().zip(w_grad.iter()).for_each(|(w, g)| {
                    *w -= g;
                });
            });

        self.weights_grad.iter_mut().for_each(|w_row| {
            w_row.iter_mut().for_each(|w| *w = 0.0);
        });
    }

    pub fn grad_norm_squared(&self) -> f32 {
        self.bias_grad.iter().map(|&x| x.powi(2)).sum::<f32>()
            + self
                .weights_grad
                .iter()
                .map(|w_row| w_row.iter().map(|&x| x.powi(2)).sum::<f32>())
                .sum::<f32>()
    }
}

impl<const PREV: usize, const SIZE: usize> Default for Layer<PREV, SIZE> {
    fn default() -> Self {
        let uniform = rand::distributions::Uniform::new(
            -f32::sqrt(6.0 / (PREV + SIZE) as f32),
            f32::sqrt(6.0 / (PREV + SIZE) as f32),
        );
        let mut rng = rand::thread_rng();
        let weights = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| uniform.sample(&mut rng))
        }));
        Self {
            weights,
            weights_grad: Box::new([[0.0; PREV]; SIZE]),
            bias: [0.1; SIZE],
            bias_grad: [0.0; SIZE],
            last_activation: [0.0; PREV],
            current_pre_activation: [0.0; SIZE],
        }
    }
}

#[derive(Debug)]
pub struct SoftMax<const SIZE: usize> {
    output: [f32; SIZE],
}

impl<const SIZE: usize> SoftMax<SIZE> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn pass_trough(&mut self, input: [f32; SIZE]) -> &[f32; SIZE] {
        let max = input
            .iter()
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap();
        let sum = input.iter().map(|x| (x - max).exp()).sum::<f32>();
        let output = input
            .iter()
            .map(|x| (x - max).exp() / sum)
            .collect::<Vec<f32>>()
            .try_into()
            .unwrap();
        self.output = output;
        &self.output
    }

    pub fn backprop(&mut self, grad: &[f32; SIZE]) -> [f32; SIZE] {
        let softmax = &self.output;
        let out = softmax
            .iter()
            .enumerate()
            .map(|(i, sm)| {
                sm * (grad[i]
                    - softmax
                        .iter()
                        .zip(grad.iter())
                        .map(|(s, g)| s * g)
                        .sum::<f32>())
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        out
    }

    pub fn commit_grad(&mut self) {
        // Do nothing
    }

    pub fn grad_norm_squared(&self) -> f32 {
        0.0
    }
}

impl<const SIZE: usize> Default for SoftMax<SIZE> {
    fn default() -> Self {
        Self {
            output: [0.0; SIZE],
        }
    }
}

fn mean_squared_error<const N: usize>(x: [f32; N], y: [f32; N]) -> f32 {
    x.iter()
        .zip(y.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>()
        / N as f32
}

fn mean_squared_error_grad<const N: usize>(x: &[f32; N], y: &[f32; N]) -> [f32; N] {
    x.iter()
        .zip(y.iter())
        .map(|(a, b)| 2.0 * (a - b))
        .collect::<Vec<f32>>()
        .try_into()
        .unwrap()
}

fn binary_cross_entropy_error<const N: usize>(x: [f32; N], y: usize) -> f32 {
    -(x[y].max(1e-15)).ln()
}

fn binary_cross_entropy_grad<const N: usize>(x: &[f32; N], y: usize) -> [f32; N] {
    let mut grad = [0.0; N];
    grad[y] = -1.0 / (x[y].max(1e-15));
    grad
}

// fn cross_entropy_error<const N: usize>(x: [f32; N], y: [f32; N]) -> f32 {
//     -x.iter().zip(y.iter()).map(|(a, b)| a * b.ln()).sum::<f32>()
// }

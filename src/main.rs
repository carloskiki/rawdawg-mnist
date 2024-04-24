use std::{
    fs::File,
    io::BufReader,
};

use idxreader::IdxReader;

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

fn main() {
    let file = File::open(TRAIN_IMG).unwrap();
    let mut reader = BufReader::new(file);
    let mut idx_reader = IdxReader::new(&mut reader).unwrap();
    let mut buf = vec![0; idx_reader.item_size()];
    idx_reader.next_in(&mut buf).unwrap().unwrap();
    println!("{:?}", buf);
}

struct Network {
    layer1: Layer<784, 16>,
    layer2: Layer<16, 16>,
    layer3: Layer<16, 10>,
}

impl Network {
    fn new() -> Self {
        Self {
            layer1: Layer::new(),
            layer2: Layer::new(),
            layer3: Layer::new(),
        }
    }

    fn forward(&self, input: &[u8]) -> [f64; 10] {}
}

pub struct Layer<const PREV: usize, const SIZE: usize> {
    weights: [[f32; PREV]; SIZE],
    bias: [f32; SIZE],
}

impl<const PREV: usize, const SIZE: usize> Layer<PREV, SIZE> {
    pub fn new() -> Self {
        let weights = rand::random();
        Self {
            weights,
            bias: [0.0; SIZE],
        }
    }
}

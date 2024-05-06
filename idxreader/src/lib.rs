use std::io::{Read, Seek};

use thiserror::Error;

#[derive(Debug)]
pub struct IdxReader<R> {
    dims: Box<[u32]>,
    data_type: IdxDataType,
    reader: R,
    // Used for faster random access than using `seek` on the reader.
    file_pos: u64,
}

pub type IdxReaderResult<T> = Result<T, IdxReaderError>;

impl<R: Read> IdxReader<R> {
    /// Create a new IdxReader from the given reader.
    pub fn new(mut reader: R) -> IdxReaderResult<Self> {
        let mut buf = [0; 4];
        reader.read_exact(&mut buf)?;
        if buf[0..2] != [0, 0] {
            return Err(IdxReaderError::MagicBytes);
        }
        let data_type = IdxDataType::from_byte(buf[2]).ok_or(IdxReaderError::DataType)?;
        let dim_count = buf[3];
        let mut dims = Vec::with_capacity(dim_count as usize);
        for _ in 0..dim_count {
            reader.read_exact(&mut buf)?;
            dims.push(u32::from_be_bytes(buf));
        }
        let file_pos = 4 + dim_count as u64 * 4;
        
        Ok(IdxReader {
            dims: dims.into_boxed_slice(),
            data_type,
            reader,
            file_pos,
        })
    }

    pub fn dimensions(&self) -> &[u32] {
        &self.dims
    }

    pub fn data_type(&self) -> IdxDataType {
        self.data_type
    }

    /// Return the size of each item produced by the `next_in` function, in bytes.
    pub fn item_size(&self) -> usize {
        let data_size = match self.data_type {
            IdxDataType::U8 | IdxDataType::I8 => 1,
            IdxDataType::I16 => 2,
            IdxDataType::I32 | IdxDataType::F32 => 4,
            IdxDataType::F64 => 8,
        };

        data_size * self.dims[1..].iter().product::<u32>() as usize
    }

    pub fn next_in(&mut self, buf: &mut [u8]) -> Option<Result<(), IdxReaderError>> {
        let new_pos = self.file_pos + self.item_size() as u64;
        if new_pos > self.file_size() {
            return None;
        } 
        self.file_pos = new_pos;
        let result = self.reader.read_exact(buf);
        Some(result.map_err(IdxReaderError::from))
    }

    fn file_size(&self) -> u64 {
        4 + self.dims.len() as u64 * 4
            + self.item_size() as u64 * self.dims[0] as u64
    }
}

impl<R: Read + Seek> IdxReader<R> {
    pub fn index_in(&mut self, index: u32, buf: &mut [u8]) -> IdxReaderResult<()> {
        let new_pos = 4 + self.item_size() as u64 * index as u64;
        self.reader.seek(std::io::SeekFrom::Start(new_pos))?;
        self.file_pos = new_pos;
        self.reader.read_exact(buf).map_err(IdxReaderError::from)
    }

    pub fn reset(&mut self) -> IdxReaderResult<()> {
        self.reader.seek(std::io::SeekFrom::Start(4 + self.dims.len() as u64 * 4))?;
        self.file_pos = 4 + self.dims.len() as u64 * 4;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdxDataType {
    U8,
    I8,
    I16,
    I32,
    F32,
    F64,
}

impl IdxDataType {
    fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            0x08 => Some(IdxDataType::U8),
            0x09 => Some(IdxDataType::I8),
            0x0B => Some(IdxDataType::I16),
            0x0C => Some(IdxDataType::I32),
            0x0D => Some(IdxDataType::F32),
            0x0E => Some(IdxDataType::F64),
            _ => None,
        }
    }
}

#[derive(Debug, Error)]
pub enum IdxReaderError {
    #[error("incorrect magic bytes at the beginning of input stream, expected: [0x00, 0x00] as the first two bytes")]
    MagicBytes,
    #[error("unkown data type specified in the header")]
    DataType,
    #[error("IO error encountered while reading input stream")]
    IO(#[from] std::io::Error),
}

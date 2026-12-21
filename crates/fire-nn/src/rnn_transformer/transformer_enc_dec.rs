//! Standard Transformer encoder, decoder, and full encoder-decoder modules.

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use super::multihead_attn::MultiheadAttention;
use crate::linear::Linear;
use crate::mlp_drop::Dropout;
use crate::module::Module;
use crate::norm::LayerNorm;

/// Feed-forward activation choice for standard Transformer layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TransformerActivation {
    #[default]
    Relu,
    Gelu,
}

impl TransformerActivation {
    fn apply(self, x: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Relu => x.relu(),
            Self::Gelu => x.gelu(),
        }
    }
}

/// Standard Transformer encoder layer matching `torch.nn.TransformerEncoderLayer`.
#[derive(Debug, Clone)]
pub struct TransformerEncoderLayer {
    pub self_attn: MultiheadAttention,
    pub linear1: Linear,
    pub dropout: Dropout,
    pub linear2: Linear,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub dropout1: Dropout,
    pub dropout2: Dropout,
    pub activation: TransformerActivation,
    pub norm_first: bool,
    pub batch_first: bool,
    training: bool,
}

impl TransformerEncoderLayer {
    /// Creates a `TransformerEncoderLayer`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        nhead: usize,
        dim_feedforward: usize,
        dropout: f32,
        activation: TransformerActivation,
        layer_norm_eps: f32,
        batch_first: bool,
        norm_first: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        let self_attn =
            MultiheadAttention::new(d_model, nhead, dropout, true, batch_first, seed, device)?;
        let linear1 = Linear::new(d_model, dim_feedforward, true, seed.wrapping_add(1), device)?;
        let linear2 = Linear::new(dim_feedforward, d_model, true, seed.wrapping_add(2), device)?;
        let norm1 = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let norm2 = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let dp = Dropout::new(dropout, seed.wrapping_add(3))?;
        let dropout1 = Dropout::new(dropout, seed.wrapping_add(4))?;
        let dropout2 = Dropout::new(dropout, seed.wrapping_add(5))?;
        Ok(Self {
            self_attn,
            linear1,
            dropout: dp,
            linear2,
            norm1,
            norm2,
            dropout1,
            dropout2,
            activation,
            norm_first,
            batch_first,
            training: true,
        })
    }

    fn sa_block(
        &self,
        x: &Tensor,
        src_mask: Option<&Tensor>,
        src_key_padding_mask: Option<&Tensor>,
        is_causal: bool,
    ) -> FireResult<Tensor> {
        let (attn, _) = self.self_attn.forward_qkv(
            x,
            x,
            x,
            src_key_padding_mask,
            src_mask,
            false,
            is_causal,
        )?;
        self.dropout1.forward(&attn)
    }

    fn ff_block(&self, x: &Tensor) -> FireResult<Tensor> {
        let h = self.activation.apply(&self.linear1.forward(x)?)?;
        let h = self.dropout.forward(&h)?;
        let out = self.linear2.forward(&h)?;
        self.dropout2.forward(&out)
    }

    /// Runs the encoder layer on `src` with optional `src_mask`, `src_key_padding_mask`, and `is_causal`.
    pub fn forward_src(
        &self,
        src: &Tensor,
        src_mask: Option<&Tensor>,
        src_key_padding_mask: Option<&Tensor>,
        is_causal: bool,
    ) -> FireResult<Tensor> {
        if self.norm_first {
            let x = src.add(&self.sa_block(
                &self.norm1.forward(src)?,
                src_mask,
                src_key_padding_mask,
                is_causal,
            )?)?;
            x.add(&self.ff_block(&self.norm2.forward(&x)?)?)
        } else {
            let x = self.norm1.forward(&src.add(&self.sa_block(
                src,
                src_mask,
                src_key_padding_mask,
                is_causal,
            )?)?)?;
            self.norm2.forward(&x.add(&self.ff_block(&x)?)?)
        }
    }

    pub fn forward(&self, src: &Tensor) -> FireResult<Tensor> {
        self.forward_src(src, None, None, false)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (name, t) in self.self_attn.named_parameters() {
            out.push((format!("self_attn.{name}"), t));
        }
        for (name, t) in self.linear1.named_parameters() {
            out.push((format!("linear1.{name}"), t));
        }
        for (name, t) in self.linear2.named_parameters() {
            out.push((format!("linear2.{name}"), t));
        }
        for (name, t) in self.norm1.named_parameters() {
            out.push((format!("norm1.{name}"), t));
        }
        for (name, t) in self.norm2.named_parameters() {
            out.push((format!("norm2.{name}"), t));
        }
        out
    }
}

impl Module for TransformerEncoderLayer {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        TransformerEncoderLayer::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        TransformerEncoderLayer::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        TransformerEncoderLayer::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        self.self_attn.train(mode);
        self.linear1.train(mode);
        self.linear2.train(mode);
        self.norm1.train(mode);
        self.norm2.train(mode);
        self.dropout.train(mode);
        self.dropout1.train(mode);
        self.dropout2.train(mode);
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.self_attn.to_device_dtype(device, dtype)?;
        self.linear1.to_device_dtype(device, dtype)?;
        self.linear2.to_device_dtype(device, dtype)?;
        self.norm1.to_device_dtype(device, dtype)?;
        self.norm2.to_device_dtype(device, dtype)?;
        Ok(())
    }
}

/// Stack of [`TransformerEncoderLayer`]s with optional final [`LayerNorm`], matching
/// `torch.nn.TransformerEncoder`.
#[derive(Debug, Clone)]
pub struct TransformerEncoder {
    pub layers: Vec<TransformerEncoderLayer>,
    pub norm: Option<LayerNorm>,
    training: bool,
}

impl TransformerEncoder {
    /// Creates a `TransformerEncoder` from explicit `layers` and optional final `norm`.
    pub fn new(layers: Vec<TransformerEncoderLayer>, norm: Option<LayerNorm>) -> Self {
        Self {
            layers,
            norm,
            training: true,
        }
    }

    /// Runs all encoder layers sequentially followed by optional `norm`.
    pub fn forward_src(
        &self,
        src: &Tensor,
        mask: Option<&Tensor>,
        src_key_padding_mask: Option<&Tensor>,
        is_causal: bool,
    ) -> FireResult<Tensor> {
        let mut out = src.clone();
        for layer in &self.layers {
            out = layer.forward_src(&out, mask, src_key_padding_mask, is_causal)?;
        }
        if let Some(ref n) = self.norm {
            out = n.forward(&out)?;
        }
        Ok(out)
    }

    pub fn forward(&self, src: &Tensor) -> FireResult<Tensor> {
        self.forward_src(src, None, None, false)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            for (name, t) in layer.named_parameters() {
                out.push((format!("layers.{i}.{name}"), t));
            }
        }
        if let Some(ref n) = self.norm {
            for (name, t) in n.named_parameters() {
                out.push((format!("norm.{name}"), t));
            }
        }
        out
    }
}

impl Module for TransformerEncoder {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        TransformerEncoder::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        TransformerEncoder::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        TransformerEncoder::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        for layer in &mut self.layers {
            layer.train(mode);
        }
        if let Some(ref mut n) = self.norm {
            n.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        for layer in &mut self.layers {
            layer.to_device_dtype(device, dtype)?;
        }
        if let Some(ref mut n) = self.norm {
            n.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// Standard Transformer decoder layer (self-attention + cross-attention + FFN) matching
/// `torch.nn.TransformerDecoderLayer`.
#[derive(Debug, Clone)]
pub struct TransformerDecoderLayer {
    pub self_attn: MultiheadAttention,
    pub multihead_attn: MultiheadAttention,
    pub linear1: Linear,
    pub dropout: Dropout,
    pub linear2: Linear,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub norm3: LayerNorm,
    pub dropout1: Dropout,
    pub dropout2: Dropout,
    pub dropout3: Dropout,
    pub activation: TransformerActivation,
    pub norm_first: bool,
    pub batch_first: bool,
    training: bool,
}

impl TransformerDecoderLayer {
    /// Creates a `TransformerDecoderLayer`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        nhead: usize,
        dim_feedforward: usize,
        dropout: f32,
        activation: TransformerActivation,
        layer_norm_eps: f32,
        batch_first: bool,
        norm_first: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        let self_attn =
            MultiheadAttention::new(d_model, nhead, dropout, true, batch_first, seed, device)?;
        let multihead_attn = MultiheadAttention::new(
            d_model,
            nhead,
            dropout,
            true,
            batch_first,
            seed.wrapping_add(1),
            device,
        )?;
        let linear1 = Linear::new(d_model, dim_feedforward, true, seed.wrapping_add(2), device)?;
        let linear2 = Linear::new(dim_feedforward, d_model, true, seed.wrapping_add(3), device)?;
        let norm1 = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let norm2 = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let norm3 = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let dp = Dropout::new(dropout, seed.wrapping_add(4))?;
        let dropout1 = Dropout::new(dropout, seed.wrapping_add(5))?;
        let dropout2 = Dropout::new(dropout, seed.wrapping_add(6))?;
        let dropout3 = Dropout::new(dropout, seed.wrapping_add(7))?;
        Ok(Self {
            self_attn,
            multihead_attn,
            linear1,
            dropout: dp,
            linear2,
            norm1,
            norm2,
            norm3,
            dropout1,
            dropout2,
            dropout3,
            activation,
            norm_first,
            batch_first,
            training: true,
        })
    }

    fn sa_block(
        &self,
        x: &Tensor,
        tgt_mask: Option<&Tensor>,
        tgt_key_padding_mask: Option<&Tensor>,
        tgt_is_causal: bool,
    ) -> FireResult<Tensor> {
        let (attn, _) = self.self_attn.forward_qkv(
            x,
            x,
            x,
            tgt_key_padding_mask,
            tgt_mask,
            false,
            tgt_is_causal,
        )?;
        self.dropout1.forward(&attn)
    }

    fn mha_block(
        &self,
        x: &Tensor,
        memory: &Tensor,
        memory_mask: Option<&Tensor>,
        memory_key_padding_mask: Option<&Tensor>,
        memory_is_causal: bool,
    ) -> FireResult<Tensor> {
        let (attn, _) = self.multihead_attn.forward_qkv(
            x,
            memory,
            memory,
            memory_key_padding_mask,
            memory_mask,
            false,
            memory_is_causal,
        )?;
        self.dropout2.forward(&attn)
    }

    fn ff_block(&self, x: &Tensor) -> FireResult<Tensor> {
        let h = self.activation.apply(&self.linear1.forward(x)?)?;
        let h = self.dropout.forward(&h)?;
        let out = self.linear2.forward(&h)?;
        self.dropout3.forward(&out)
    }

    /// Runs the decoder layer on `(tgt, memory)` with self-attention, cross-attention, and FFN.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tgt_memory(
        &self,
        tgt: &Tensor,
        memory: &Tensor,
        tgt_mask: Option<&Tensor>,
        memory_mask: Option<&Tensor>,
        tgt_key_padding_mask: Option<&Tensor>,
        memory_key_padding_mask: Option<&Tensor>,
        tgt_is_causal: bool,
        memory_is_causal: bool,
    ) -> FireResult<Tensor> {
        if self.norm_first {
            let x = tgt.add(&self.sa_block(
                &self.norm1.forward(tgt)?,
                tgt_mask,
                tgt_key_padding_mask,
                tgt_is_causal,
            )?)?;
            let x = x.add(&self.mha_block(
                &self.norm2.forward(&x)?,
                memory,
                memory_mask,
                memory_key_padding_mask,
                memory_is_causal,
            )?)?;
            x.add(&self.ff_block(&self.norm3.forward(&x)?)?)
        } else {
            let x = self.norm1.forward(&tgt.add(&self.sa_block(
                tgt,
                tgt_mask,
                tgt_key_padding_mask,
                tgt_is_causal,
            )?)?)?;
            let x = self.norm2.forward(&x.add(&self.mha_block(
                &x,
                memory,
                memory_mask,
                memory_key_padding_mask,
                memory_is_causal,
            )?)?)?;
            self.norm3.forward(&x.add(&self.ff_block(&x)?)?)
        }
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (name, t) in self.self_attn.named_parameters() {
            out.push((format!("self_attn.{name}"), t));
        }
        for (name, t) in self.multihead_attn.named_parameters() {
            out.push((format!("multihead_attn.{name}"), t));
        }
        for (name, t) in self.linear1.named_parameters() {
            out.push((format!("linear1.{name}"), t));
        }
        for (name, t) in self.linear2.named_parameters() {
            out.push((format!("linear2.{name}"), t));
        }
        for (name, t) in self.norm1.named_parameters() {
            out.push((format!("norm1.{name}"), t));
        }
        for (name, t) in self.norm2.named_parameters() {
            out.push((format!("norm2.{name}"), t));
        }
        for (name, t) in self.norm3.named_parameters() {
            out.push((format!("norm3.{name}"), t));
        }
        out
    }
}

impl Module for TransformerDecoderLayer {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.forward_tgt_memory(x, x, None, None, None, None, false, false)
    }

    fn parameters(&self) -> Vec<Tensor> {
        TransformerDecoderLayer::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        TransformerDecoderLayer::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        self.self_attn.train(mode);
        self.multihead_attn.train(mode);
        self.linear1.train(mode);
        self.linear2.train(mode);
        self.norm1.train(mode);
        self.norm2.train(mode);
        self.norm3.train(mode);
        self.dropout.train(mode);
        self.dropout1.train(mode);
        self.dropout2.train(mode);
        self.dropout3.train(mode);
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.self_attn.to_device_dtype(device, dtype)?;
        self.multihead_attn.to_device_dtype(device, dtype)?;
        self.linear1.to_device_dtype(device, dtype)?;
        self.linear2.to_device_dtype(device, dtype)?;
        self.norm1.to_device_dtype(device, dtype)?;
        self.norm2.to_device_dtype(device, dtype)?;
        self.norm3.to_device_dtype(device, dtype)?;
        Ok(())
    }
}

/// Stack of [`TransformerDecoderLayer`]s with optional final [`LayerNorm`], matching
/// `torch.nn.TransformerDecoder`.
#[derive(Debug, Clone)]
pub struct TransformerDecoder {
    pub layers: Vec<TransformerDecoderLayer>,
    pub norm: Option<LayerNorm>,
    training: bool,
}

impl TransformerDecoder {
    /// Creates a `TransformerDecoder` from explicit `layers` and optional final `norm`.
    pub fn new(layers: Vec<TransformerDecoderLayer>, norm: Option<LayerNorm>) -> Self {
        Self {
            layers,
            norm,
            training: true,
        }
    }

    /// Runs all decoder layers sequentially on `(tgt, memory)` followed by optional `norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tgt_memory(
        &self,
        tgt: &Tensor,
        memory: &Tensor,
        tgt_mask: Option<&Tensor>,
        memory_mask: Option<&Tensor>,
        tgt_key_padding_mask: Option<&Tensor>,
        memory_key_padding_mask: Option<&Tensor>,
        tgt_is_causal: bool,
        memory_is_causal: bool,
    ) -> FireResult<Tensor> {
        let mut out = tgt.clone();
        for layer in &self.layers {
            out = layer.forward_tgt_memory(
                &out,
                memory,
                tgt_mask,
                memory_mask,
                tgt_key_padding_mask,
                memory_key_padding_mask,
                tgt_is_causal,
                memory_is_causal,
            )?;
        }
        if let Some(ref n) = self.norm {
            out = n.forward(&out)?;
        }
        Ok(out)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            for (name, t) in layer.named_parameters() {
                out.push((format!("layers.{i}.{name}"), t));
            }
        }
        if let Some(ref n) = self.norm {
            for (name, t) in n.named_parameters() {
                out.push((format!("norm.{name}"), t));
            }
        }
        out
    }
}

impl Module for TransformerDecoder {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.forward_tgt_memory(x, x, None, None, None, None, false, false)
    }

    fn parameters(&self) -> Vec<Tensor> {
        TransformerDecoder::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        TransformerDecoder::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        for layer in &mut self.layers {
            layer.train(mode);
        }
        if let Some(ref mut n) = self.norm {
            n.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        for layer in &mut self.layers {
            layer.to_device_dtype(device, dtype)?;
        }
        if let Some(ref mut n) = self.norm {
            n.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// Full encoder-decoder Transformer matching `torch.nn.Transformer`.
#[derive(Debug, Clone)]
pub struct Transformer {
    pub encoder: TransformerEncoder,
    pub decoder: TransformerDecoder,
    pub d_model: usize,
    pub nhead: usize,
    pub batch_first: bool,
    training: bool,
}

impl Transformer {
    /// Creates a full encoder-decoder `Transformer` with `num_encoder_layers` and `num_decoder_layers`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        nhead: usize,
        num_encoder_layers: usize,
        num_decoder_layers: usize,
        dim_feedforward: usize,
        dropout: f32,
        activation: TransformerActivation,
        layer_norm_eps: f32,
        batch_first: bool,
        norm_first: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        let mut enc_layers = Vec::with_capacity(num_encoder_layers);
        for i in 0..num_encoder_layers {
            enc_layers.push(TransformerEncoderLayer::new(
                d_model,
                nhead,
                dim_feedforward,
                dropout,
                activation,
                layer_norm_eps,
                batch_first,
                norm_first,
                seed.wrapping_add((i as u64).wrapping_mul(31)),
                device,
            )?);
        }
        let enc_norm = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let encoder = TransformerEncoder::new(enc_layers, Some(enc_norm));

        let mut dec_layers = Vec::with_capacity(num_decoder_layers);
        let dec_base = seed.wrapping_add(10_000);
        for i in 0..num_decoder_layers {
            dec_layers.push(TransformerDecoderLayer::new(
                d_model,
                nhead,
                dim_feedforward,
                dropout,
                activation,
                layer_norm_eps,
                batch_first,
                norm_first,
                dec_base.wrapping_add((i as u64).wrapping_mul(31)),
                device,
            )?);
        }
        let dec_norm = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let decoder = TransformerDecoder::new(dec_layers, Some(dec_norm));

        Ok(Self {
            encoder,
            decoder,
            d_model,
            nhead,
            batch_first,
            training: true,
        })
    }

    /// Constructs a `Transformer` from explicit encoder and decoder stacks.
    pub fn from_parts(
        encoder: TransformerEncoder,
        decoder: TransformerDecoder,
        d_model: usize,
        nhead: usize,
        batch_first: bool,
    ) -> FireResult<Self> {
        if d_model == 0 || nhead == 0 || !d_model.is_multiple_of(nhead) {
            return Err(FireError::InvalidArgument(format!(
                "Transformer requires d_model ({d_model}) > 0 divisible by nhead ({nhead}) > 0"
            )));
        }
        Ok(Self {
            encoder,
            decoder,
            d_model,
            nhead,
            batch_first,
            training: true,
        })
    }

    /// Generates an additive `[sz, sz]` causal attention mask (`0.0` for `j <= i`, `-inf` for `j > i`)
    /// matching `torch.nn.Transformer.generate_square_subsequent_mask`.
    pub fn generate_square_subsequent_mask(
        sz: usize,
        dtype: DType,
        device: Device,
    ) -> FireResult<Tensor> {
        Tensor::full_with_dtype(&[sz, sz], f64::NEG_INFINITY, dtype, device)?.triu(1)
    }

    /// Runs the full encoder-decoder forward pass `decoder(tgt, encoder(src))`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_src_tgt(
        &self,
        src: &Tensor,
        tgt: &Tensor,
        src_mask: Option<&Tensor>,
        tgt_mask: Option<&Tensor>,
        memory_mask: Option<&Tensor>,
        src_key_padding_mask: Option<&Tensor>,
        tgt_key_padding_mask: Option<&Tensor>,
        memory_key_padding_mask: Option<&Tensor>,
        src_is_causal: bool,
        tgt_is_causal: bool,
        memory_is_causal: bool,
    ) -> FireResult<Tensor> {
        if src.rank() != tgt.rank() || (src.rank() != 2 && src.rank() != 3) {
            return Err(FireError::ShapeMismatch(format!(
                "Transformer expects matching 2D or 3D src and tgt, got {} and {}",
                src.shape(),
                tgt.shape()
            )));
        }
        let feat_dim = src.rank() - 1;
        if src.dims()[feat_dim] != self.d_model || tgt.dims()[feat_dim] != self.d_model {
            return Err(FireError::ShapeMismatch(format!(
                "Transformer feature dim must equal d_model={}, got src={} and tgt={}",
                self.d_model,
                src.shape(),
                tgt.shape()
            )));
        }
        if src.rank() == 3 {
            let batch_dim = if self.batch_first { 0 } else { 1 };
            if src.dims()[batch_dim] != tgt.dims()[batch_dim] {
                return Err(FireError::ShapeMismatch(format!(
                    "Transformer batch size mismatch: src={} vs tgt={}",
                    src.shape(),
                    tgt.shape()
                )));
            }
        }
        let memory =
            self.encoder
                .forward_src(src, src_mask, src_key_padding_mask, src_is_causal)?;
        self.decoder.forward_tgt_memory(
            tgt,
            &memory,
            tgt_mask,
            memory_mask,
            tgt_key_padding_mask,
            memory_key_padding_mask,
            tgt_is_causal,
            memory_is_causal,
        )
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (name, t) in self.encoder.named_parameters() {
            out.push((format!("encoder.{name}"), t));
        }
        for (name, t) in self.decoder.named_parameters() {
            out.push((format!("decoder.{name}"), t));
        }
        out
    }
}

impl Module for Transformer {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.forward_src_tgt(
            x, x, None, None, None, None, None, None, false, false, false,
        )
    }

    fn parameters(&self) -> Vec<Tensor> {
        Transformer::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Transformer::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        self.encoder.train(mode);
        self.decoder.train(mode);
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.encoder.to_device_dtype(device, dtype)?;
        self.decoder.to_device_dtype(device, dtype)?;
        Ok(())
    }
}

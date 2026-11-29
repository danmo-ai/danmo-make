use crate::weights::{LoraRoute, WeightError};

pub fn route(module: &str) -> Result<LoraRoute, WeightError> {
    let mut name = module.trim().trim_matches('.').to_string();
    for prefix in ["transformer.", "diffusion_model.", "model."] {
        if let Some(rest) = name.strip_prefix(prefix) {
            name = rest.to_string();
        }
    }
    name = name.replace(".to_out.0", ".attn_out");
    if name.contains(".norm.") || name.contains("norm.query") || name.contains("norm.key") {
        return Ok(LoraRoute::Skip);
    }
    Ok(LoraRoute::One(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_and_peft_names_land_on_linear_parameters() {
        assert_eq!(
            route("transformer.single_blocks.0.q_proj").unwrap(),
            LoraRoute::One("single_blocks.0.q_proj".into())
        );
        assert_eq!(
            route("content_mode_blocks.image.0.mlp_in").unwrap(),
            LoraRoute::One("content_mode_blocks.image.0.mlp_in".into())
        );
        assert_eq!(
            route("single_blocks.0.norm.query_norm").unwrap(),
            LoraRoute::Skip
        );
    }
}

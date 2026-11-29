use crate::weights::{LoraRoute, WeightError};

pub(super) fn route_ernie_image(module: &str) -> Result<LoraRoute, WeightError> {
    let mut module = module.trim().trim_matches('.').to_string();
    while module.contains("..") {
        module = module.replace("..", ".");
    }
    for prefix in [
        "transformer.",
        "ernie_image_transformer.",
        "transformer.transformer.",
        "diffusion_model.",
        "pipe.transformer.",
        "model.",
    ] {
        if let Some(rest) = module.strip_prefix(prefix) {
            module = rest.to_string();
            break;
        }
    }
    let module = module.replace(".base_model.model.", ".");
    let module = module
        .strip_suffix(".weight")
        .or_else(|| module.strip_suffix(".bias"))
        .unwrap_or(&module)
        .to_string();
    let lower = module.to_lowercase();
    if (lower.contains("norm") && !lower.contains("modulation") && !module.ends_with(".linear"))
        || module.ends_with("_ln")
    {
        return Ok(LoraRoute::Skip);
    }
    Ok(LoraRoute::One(module))
}

#[cfg(test)]
mod tests {
    use super::route_ernie_image;
    use crate::weights::LoraRoute;

    #[test]
    fn diffusers_paths_land_on_native_dit_linears() {
        for (input, expected) in [
            (
                "transformer.layers.3.self_attention.to_q",
                "layers.3.self_attention.to_q",
            ),
            (
                "diffusion_model.layers.7.mlp.linear_fc2",
                "layers.7.mlp.linear_fc2",
            ),
            ("transformer.final_linear.weight", "final_linear"),
            (
                "model.layers.1.self_attention.to_out.0.weight",
                "layers.1.self_attention.to_out.0",
            ),
        ] {
            match route_ernie_image(input).unwrap() {
                LoraRoute::One(module) => assert_eq!(module, expected, "{input}"),
                other => panic!("{input} routed to {other:?}"),
            }
        }
        assert!(matches!(
            route_ernie_image("transformer.layers.0.adaLN_sa_ln").unwrap(),
            LoraRoute::Skip
        ));
    }
}

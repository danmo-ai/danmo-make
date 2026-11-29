pub mod bundle;
pub mod conditioner;
pub mod dit;
pub mod layout;
pub mod noise;
pub mod session;
pub mod vae;

use crate::contract::{EngineOutput, EngineRequest, ExecutionContext, ResolvedRun};
use crate::error::EngineError;
use crate::families::{FacadeFamily, FacadeSession};
use crate::ports::ResolvePort;
use crate::runtime::GgmlContext;

pub struct MiniMaxH3ImageFamily;

struct PreparedSession {
    prepared: session::Prepared,
    bundle: bundle::Bundle,
    metadata: serde_json::Value,
}

impl FacadeFamily for MiniMaxH3ImageFamily {
    fn prepare(
        &self,
        _ctx: &GgmlContext,
        run: &ResolvedRun,
        request: &EngineRequest,
        resolver: &dyn ResolvePort,
        exec: &ExecutionContext,
    ) -> Result<Box<dyn FacadeSession>, EngineError> {
        let bundle = bundle::Bundle::open(&run.bundle, run.version.as_deref())
            .map_err(|error| EngineError::message(error.to_string()))?;
        let prepared = match request {
            EngineRequest::ImageCreate(request) => {
                session::Prepared::Create(session::prepare_create(request)?)
            }
            EngineRequest::ImageEdit(request) => {
                let mut images = Vec::with_capacity(1 + request.reference_asset_ids.len());
                images.push(resolver.read_source_image(run, &request.source_asset_id)?);
                for id in &request.reference_asset_ids {
                    images.push(resolver.read_source_image(run, id)?);
                }
                session::Prepared::Edit(session::prepare_edit(request, images, exec)?)
            }
            _ => {
                return Err(EngineError::bad_request(
                    "MiniMax H3 Image expects image create or rewrite",
                ))
            }
        };
        let metadata = match request {
            EngineRequest::ImageCreate(request) => request.metadata.clone(),
            EngineRequest::ImageEdit(request) => request.metadata.clone(),
            _ => unreachable!(),
        };
        exec.log(
            "info",
            &format!(
                "minimax_h3_image action={} version={} references={}",
                run.action.as_str(),
                run.version.as_deref().unwrap_or("bf16"),
                match &prepared {
                    session::Prepared::Create(_) => 0,
                    session::Prepared::Edit(request) => request.references.len(),
                }
            ),
        )?;
        Ok(Box::new(PreparedSession {
            prepared,
            bundle,
            metadata,
        }))
    }
}

impl FacadeSession for PreparedSession {
    fn infer(
        &mut self,
        _ctx: &GgmlContext,
        exec: &ExecutionContext,
    ) -> Result<EngineOutput, EngineError> {
        let prepared = self.prepared.clone();
        let bundle = self.bundle.clone();
        let exec_job = exec.clone();
        let images = crate::runtime::mlx_executor()
            .map_err(|error| EngineError::message(error.to_string()))?
            .execute("minimax h3 image", move |_, stream, _, _| {
                session::execute(&prepared, &bundle, &exec_job, stream)
                    .map_err(|error| danmo_mlx::Error::new("MiniMax H3 Image", error.to_string()))
            })
            .map_err(|error| {
                if error.to_string().contains("cancelled") {
                    EngineError::Cancelled
                } else {
                    EngineError::message(error.to_string())
                }
            })?;
        Ok(session::output(
            &self.prepared,
            images,
            self.metadata.clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{Action, NoopObserver};
    use danmo_contracts::ImageGenerationRequest;
    use std::sync::Arc;

    #[test]
    fn family_is_available_for_create_and_edit() {
        crate::session::ensure_available("minimax_h3_image", Action::ImageCreate).unwrap();
        crate::session::ensure_available("minimax_h3_image", Action::ImageEdit).unwrap();
    }

    #[test]
    fn create_validation_rejects_non_pdd_options() {
        let request = ImageGenerationRequest {
            model: "minimax-h3-image".into(),
            title: String::new(),
            prompt: "an apple".into(),
            negative_prompt: String::new(),
            size: "512x512".into(),
            n: 1,
            steps: Some(4),
            guidance: Some(1.0),
            seed: Some(1),
            scheduler: None,
            scheduler_shift: None,
            use_empirical_mu: false,
            use_pe: None,
            layout_boxes: Vec::new(),
            prompt_mode: Default::default(),
            adapters: Vec::new(),
            structural_guide: None,
            metadata: serde_json::json!({}),
            preview: false,
            priority: "normal".into(),
        };
        assert!(session::prepare_create(&request).is_err());
    }

    #[test]
    fn execution_context_is_available_for_cancellation() {
        let _exec = ExecutionContext::new("h3-test", Arc::new(NoopObserver));
    }
}

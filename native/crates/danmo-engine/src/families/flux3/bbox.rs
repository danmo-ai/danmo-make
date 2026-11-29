use danmo_contracts::ImageLayoutBox;
use serde_json::{json, Map, Value};

const SCALE: f32 = 1000.0;

pub struct Plan {
    pub system_key: String,
    pub prompt: String,
    pub locked: Option<Vec<Value>>,
}

pub fn validate(boxes: &[ImageLayoutBox], references: usize) -> Result<(), String> {
    let mut ids = std::collections::HashSet::new();
    for (index, row) in boxes.iter().enumerate() {
        if !valid_id(&row.id) || !ids.insert(&row.id) {
            return Err(format!(
                "layout box {} has an invalid or duplicate id",
                index + 1
            ));
        }
        if row.desc.trim().is_empty() {
            return Err(format!("layout box {} has an empty description", row.id));
        }
        if let Some(bbox) = row.bbox {
            validate_unit(bbox)?;
            if references > 0
                && (row.from.is_some() || row.src_bbox.is_some() || row.tgt_bbox.is_some())
            {
                return Err(
                    "create-style bbox cannot be mixed with edit source/target fields".into(),
                );
            }
            continue;
        }
        if references == 0 || (row.src_bbox.is_none() && row.tgt_bbox.is_none()) {
            return Err(format!(
                "layout box {} needs bbox or edit source/target boxes",
                row.id
            ));
        }
        if let Some(value) = row.src_bbox {
            validate_unit(value)?;
        }
        if let Some(value) = row.tgt_bbox {
            validate_unit(value)?;
        }
        let from = row.from.as_deref().unwrap_or("");
        let target = from == "target";
        let reference = from
            .strip_prefix("ref_image_")
            .and_then(|v| v.parse::<usize>().ok())
            .is_some_and(|v| v < references);
        if !target && !reference {
            return Err(format!(
                "layout box {} has an invalid from reference",
                row.id
            ));
        }
        if target == row.src_bbox.is_some() {
            return Err(format!(
                "layout box {} has inconsistent target/source fields",
                row.id
            ));
        }
    }
    Ok(())
}

fn validate_unit(value: [f32; 4]) -> Result<(), String> {
    if value.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0)
        || value[2] <= value[0]
        || value[3] <= value[1]
    {
        return Err("layout coordinates must be finite, ordered and inside 0..=1".into());
    }
    Ok(())
}

fn valid_id(id: &str) -> bool {
    let mut chars = id.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn grid(value: [f32; 4]) -> Vec<i32> {
    value
        .into_iter()
        .map(|v| (v.clamp(0.0, 1.0) * SCALE).round() as i32)
        .collect()
}

pub fn to_canvas(boxes: &[ImageLayoutBox]) -> Vec<Value> {
    boxes.iter().enumerate().map(|(index, row)| {
        let id = if row.id.is_empty() { format!("obj_{}", index + 1) } else { row.id.clone() };
        if let Some(bbox) = row.bbox {
            json!({"id": id, "bbox": grid(bbox), "desc": row.desc})
        } else {
            json!({"id": id, "from": row.from.clone().unwrap_or_default(), "src_bbox": row.src_bbox.map(grid), "tgt_bbox": row.tgt_bbox.map(grid), "desc": row.desc})
        }
    }).collect()
}

pub fn plan(prompt: &str, boxes: &[ImageLayoutBox], references: usize) -> Result<Plan, String> {
    validate(boxes, references)?;
    let task = if references > 0 { "i2i" } else { "t2i" };
    if !boxes.is_empty() {
        let locked = to_canvas(boxes);
        return Ok(Plan {
            system_key: format!("{task}_bbox"),
            prompt: upsampling_input(prompt, &locked),
            locked: Some(locked),
        });
    }
    if let Some((prompt, rows)) = detect(prompt) {
        return Ok(Plan {
            system_key: format!("{task}_bbox"),
            prompt: upsampling_input(&prompt, &rows),
            locked: Some(rows),
        });
    }
    Ok(Plan {
        system_key: task.into(),
        prompt: prompt.into(),
        locked: None,
    })
}

pub fn upsampling_input(prompt: &str, rows: &[Value]) -> String {
    format!("ORIGINAL PROMPT:\n{}\n\nLOCKED BOUNDING-BOX ANNOTATIONS ([y_min, x_min, y_max, x_max] on a 0-1000 canvas, with (0, 0) at the top-left). This is an authoritative JSON list of dictionaries; preserve every supplied identity, provenance value, null, and coordinate exactly:\n{}", prompt.trim(), serde_json::to_string(rows).unwrap_or_default())
}

pub fn direct_caption(
    prompt: &str,
    boxes: &[ImageLayoutBox],
    references: usize,
) -> Result<String, String> {
    validate(boxes, references)?;
    if boxes.is_empty() {
        return Ok(prompt.into());
    }
    Ok(format!(
        "{} {}",
        prompt.trim_end(),
        serde_json::to_string(&to_canvas(boxes)).unwrap_or_default()
    ))
}

pub fn is_finished(prompt: &str) -> bool {
    detect(prompt).is_some_and(|(caption, rows)| {
        rows.iter().all(|row| {
            row.get("id")
                .and_then(Value::as_str)
                .is_some_and(|id| caption.contains(&format!("<{id}>")))
        })
    })
}

pub fn detect(prompt: &str) -> Option<(String, Vec<Value>)> {
    let (text, rows) = split(prompt)?;
    if rows.is_empty()
        || !rows.iter().all(|row| {
            row.get("id").and_then(Value::as_str).is_some_and(valid_id)
                && ["bbox", "src_bbox", "tgt_bbox"]
                    .iter()
                    .any(|key| row.get(*key).and_then(valid_box).is_some())
        })
    {
        return None;
    }
    let original = text.strip_prefix("ORIGINAL PROMPT:\n").and_then(|rest| {
        rest.split_once("\n\nLOCKED BOUNDING-BOX ANNOTATIONS ")
            .map(|(prompt, _)| prompt.to_string())
    });
    Some((original.unwrap_or(text), rows))
}

fn split(text: &str) -> Option<(String, Vec<Value>)> {
    for (index, _) in text.match_indices('[').rev() {
        let Ok(Value::Array(rows)) = serde_json::from_str::<Value>(&text[index..]) else {
            continue;
        };
        return Some((text[..index].trim_end().to_string(), rows));
    }
    None
}

fn valid_box(value: &Value) -> Option<Vec<f32>> {
    let values = value.as_array()?;
    if values.len() != 4 {
        return None;
    }
    let mut out = Vec::with_capacity(4);
    for value in values {
        let number = value.as_f64()? as f32;
        if !number.is_finite() {
            return None;
        }
        out.push(number);
    }
    let max = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if out[0] < 0.0
        || out[1] < 0.0
        || out[2] <= out[0]
        || out[3] <= out[1]
        || out[2] > SCALE
        || out[3] > SCALE
        || max <= 1.0
    {
        return None;
    }
    Some(out)
}

fn iou(a: &[f32], b: &[f32]) -> f32 {
    let intersection =
        (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection;
    if union > 0.0 {
        intersection / union
    } else {
        0.0
    }
}

fn valid_added(row: &Value, caption: &str) -> Option<Value> {
    let object = row.as_object()?;
    let id = object.get("id")?.as_str()?;
    let desc = object.get("desc")?.as_str()?.trim();
    if !valid_id(id) || !caption.contains(&format!("<{id}>")) || desc.is_empty() {
        return None;
    }
    if let Some(bbox) = object.get("bbox").and_then(valid_box) {
        return Some(json!({"id": id, "bbox": bbox, "desc": desc}));
    }
    let from = object.get("from").and_then(Value::as_str).unwrap_or("");
    if !(from == "target"
        || from
            .strip_prefix("ref_image_")
            .is_some_and(|v| v.chars().all(|c| c.is_ascii_digit())))
    {
        return None;
    }
    let src = object.get("src_bbox").and_then(valid_box);
    let tgt = object.get("tgt_bbox").and_then(valid_box);
    if src.is_none() && tgt.is_none() || (from == "target") != src.is_none() {
        return None;
    }
    Some(json!({"id": id, "from": from, "src_bbox": src, "tgt_bbox": tgt, "desc": desc}))
}

pub fn reconcile(text: &str, locked: &[Value]) -> Result<String, String> {
    let Some((mut caption, mut rows)) = split(text) else {
        return Err("prompt upsampler did not return a layout table".into());
    };
    let locked_ids: std::collections::HashSet<&str> = locked
        .iter()
        .filter_map(|row| row.get("id").and_then(Value::as_str))
        .collect();
    let mut renamed = Map::new();
    for lock in locked {
        let id = lock.get("id").and_then(Value::as_str).unwrap_or("");
        if rows
            .iter()
            .any(|row| row.get("id").and_then(Value::as_str) == Some(id))
        {
            continue;
        }
        let lock_box = lock
            .get("bbox")
            .or_else(|| lock.get("tgt_bbox"))
            .or_else(|| lock.get("src_bbox"))
            .and_then(valid_box);
        let Some(lock_box) = lock_box else {
            continue;
        };
        for row in &rows {
            let Some(row_id) = row.get("id").and_then(Value::as_str) else {
                continue;
            };
            if renamed.contains_key(row_id) || locked_ids.contains(row_id) {
                continue;
            }
            let candidate = row
                .get("bbox")
                .or_else(|| row.get("tgt_bbox"))
                .or_else(|| row.get("src_bbox"))
                .and_then(valid_box);
            if candidate.is_some_and(|value| iou(&value, &lock_box) >= 0.9) {
                renamed.insert(row_id.into(), json!(id));
                break;
            }
        }
    }
    for row in &mut rows {
        if let Some(id) = row
            .get("id")
            .and_then(Value::as_str)
            .and_then(|id| renamed.get(id))
            .and_then(Value::as_str)
        {
            row["id"] = json!(id);
        }
    }
    for (old, new) in &renamed {
        caption = caption.replace(
            &format!("<{old}>"),
            &format!("<{}>", new.as_str().unwrap_or_default()),
        );
    }
    let mut output = Vec::new();
    for lock in locked {
        let id = lock.get("id").and_then(Value::as_str).unwrap_or("");
        let desc = rows
            .iter()
            .find(|row| row.get("id").and_then(Value::as_str) == Some(id))
            .and_then(|row| row.get("desc"))
            .and_then(Value::as_str)
            .unwrap_or_else(|| lock.get("desc").and_then(Value::as_str).unwrap_or(""));
        let mut row = lock.clone();
        row["desc"] = json!(desc.trim());
        output.push(row);
    }
    for row in &rows {
        if let Some(valid) = valid_added(row, &caption) {
            let id = valid.get("id").and_then(Value::as_str).unwrap_or("");
            if !output
                .iter()
                .any(|row| row.get("id").and_then(Value::as_str) == Some(id))
            {
                output.push(valid);
            }
        }
    }
    if locked.iter().any(|lock| {
        lock.get("id")
            .and_then(Value::as_str)
            .is_some_and(|id| !caption.contains(&format!("<{id}>")))
    }) {
        return Err("prompt upsampler dropped a locked layout id from the caption".into());
    }
    Ok(format!(
        "{} {}",
        caption,
        serde_json::to_string(&output).unwrap_or_default()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row() -> ImageLayoutBox {
        ImageLayoutBox {
            id: "balloon_1".into(),
            desc: "a red balloon".into(),
            bbox: Some([0.1, 0.2, 0.5, 0.6]),
            ..Default::default()
        }
    }

    #[test]
    fn normalized_boxes_become_locked_canvas_rows() {
        let plan = plan("balloons", &[row()], 0).unwrap();
        assert_eq!(plan.system_key, "t2i_bbox");
        assert_eq!(plan.locked.unwrap()[0]["bbox"], json!([100, 200, 500, 600]));
    }

    #[test]
    fn edit_boxes_accept_target_and_reference_provenance() {
        let target = ImageLayoutBox {
            id: "new_cup".into(),
            desc: "a blue cup".into(),
            from: Some("target".into()),
            tgt_bbox: Some([0.2, 0.2, 0.6, 0.6]),
            ..Default::default()
        };
        let source = ImageLayoutBox {
            id: "old_cup".into(),
            desc: "a red cup".into(),
            from: Some("ref_image_0".into()),
            src_bbox: Some([0.1, 0.1, 0.5, 0.5]),
            tgt_bbox: Some([0.2, 0.2, 0.6, 0.6]),
            ..Default::default()
        };
        validate(&[target, source], 1).unwrap();
    }

    #[test]
    fn reconcile_preserves_locked_coordinates() {
        let plan = plan("balloons", &[row()], 0).unwrap();
        let output = reconcile("A red balloon <balloon_1> [{\"id\":\"balloon_1\",\"bbox\":[1,2,3,4],\"desc\":\"changed\"}]", &plan.locked.unwrap()).unwrap();
        assert!(output.contains("[100,200,500,600]"));
        assert!(output.contains("changed"));
    }
}

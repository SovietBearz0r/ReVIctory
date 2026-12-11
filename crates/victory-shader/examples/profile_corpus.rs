//! Run with: cargo run --release -p victory-shader --features profiling
//! --example profile_corpus -- <stride> <first-arm: 0|1> <decoder|merge> <catalog-or-DXBC>...
//! Redirect stdout to a report outside the source tree.
#[cfg(feature = "profiling")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::{BTreeMap, HashSet};
    use std::io::{self, Write};
    use std::time::Duration;
    use victory_dxil::profile::{Timing, collect};

    let mut args = std::env::args_os().skip(1);
    let stride: usize = args
        .next()
        .ok_or("missing sample stride")?
        .to_string_lossy()
        .parse()?;
    let first: usize = args
        .next()
        .ok_or("missing first arm (0 or 1)")?
        .to_string_lossy()
        .parse()?;
    if stride == 0 || first > 1 {
        return Err("stride must be positive and first arm must be 0 or 1".into());
    }
    let comparison = args.next().ok_or("missing comparison (decoder or merge)")?;
    let merge = match comparison.to_str() {
        Some("decoder") => false,
        Some("merge") => true,
        _ => return Err("comparison must be decoder or merge".into()),
    };
    let inputs = args.map(std::fs::read).collect::<Result<Vec<_>, _>>()?;
    let mut shaders = Vec::new();
    let mut seen = HashSet::new();
    for input in &inputs {
        if input.starts_with(b"DXBC") {
            shaders.push(input.as_slice());
            continue;
        }
        let mut rest = input.as_slice();
        while !rest.is_empty() {
            let (header, bytes) = rest
                .split_at_checked(37)
                .ok_or("truncated catalog header")?;
            let size = u32::from_le_bytes(header[33..37].try_into()?) as usize;
            let (shader, next) = bytes
                .split_at_checked(size)
                .ok_or("truncated catalog record")?;
            if !shader.starts_with(b"DXBC") {
                return Err("catalog record does not contain DXBC".into());
            }
            rest = next;
            if seen.insert(&header[1..33]) {
                shaders.push(shader);
            }
        }
    }
    if shaders.is_empty() {
        return Err("no shader containers in the inputs".into());
    }
    shaders.sort_by_key(|shader| shader.len());
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "# corpus={} stride={stride} first_arm={first}",
        shaders.len()
    )?;
    writeln!(
        out,
        "shader\tcontainer_id\tarm\tstage\tinput_bytes\tinstructions\tdxil_bytes\ttotal_ns"
    )?;
    let mut totals: [BTreeMap<&str, Timing>; 2] = Default::default();
    let mut elapsed = [Vec::new(), Vec::new()];
    let mut translated = 0;
    for (index, shader) in shaders.into_iter().step_by(stride).enumerate() {
        let start = (first + index) % 2;
        let container_id = shader.get(4..20).map_or_else(
            || "truncated".to_owned(),
            |digest| digest.iter().map(|byte| format!("{byte:02x}")).collect(),
        );
        let mut pair = Vec::new();
        for arm in [start, 1 - start] {
            let begin = std::time::Instant::now();
            let (result, profile) = collect(merge || arm == 1, merge && arm == 1, || {
                victory_shader::emit::translate(shader)
            });
            let time = begin.elapsed();
            elapsed[arm].push(time);
            let (stage, bytes) = match &result {
                Ok(host) => (format!("{:?}", host.stage), host.dxil.len()),
                Err(_) => ("error".into(), 0),
            };
            writeln!(
                out,
                "{index}\t{container_id}\t{arm}\t{stage}\t{}\t{}\t{bytes}\t{}",
                shader.len(),
                profile.instructions,
                time.as_nanos()
            )?;
            for (name, stage) in profile.stages {
                let total = totals[arm].entry(name).or_default();
                total.calls += stage.calls;
                total.elapsed += stage.elapsed;
            }
            pair.push(result.map_err(|error| format!("{error:?}")));
        }
        if pair[0] != pair[1] {
            return Err(
                format!("shader {index} produced different DXIL, bindings or errors").into(),
            );
        }
        translated += usize::from(pair[0].is_ok());
    }
    if translated == 0 {
        return Err("no shader translated successfully".into());
    }
    writeln!(
        out,
        "# translated={translated} paired={} exact outputs and errors",
        elapsed[0].len()
    )?;
    for (arm, times) in elapsed.iter().enumerate() {
        let total: Duration = times.iter().sum();
        let mut ranked_shaders: Vec<_> = times.iter().copied().enumerate().collect();
        ranked_shaders.sort_by_key(|(_, elapsed)| std::cmp::Reverse(*elapsed));
        let cohort = times.len().div_ceil(10);
        let slow: Duration = ranked_shaders[..cohort].iter().map(|(_, time)| *time).sum();
        writeln!(
            out,
            "# arm={arm} total_ms={:.3} slowest={cohort} slowest_share={:.2}%",
            total.as_secs_f64() * 1e3,
            slow.as_secs_f64() / total.as_secs_f64() * 100.
        )?;
        for (index, time) in ranked_shaders.into_iter().take(10) {
            writeln!(
                out,
                "# arm={arm} slow_shader={index} ms={:.3}",
                time.as_secs_f64() * 1e3
            )?;
        }
        let mut ranked: Vec<_> = totals[arm].iter().collect();
        ranked.sort_by_key(|(_, timing)| std::cmp::Reverse(timing.elapsed));
        for (stage, timing) in ranked {
            writeln!(
                out,
                "# arm={arm} stage={stage} calls={} ms={:.3}",
                timing.calls,
                timing.elapsed.as_secs_f64() * 1e3
            )?;
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(not(feature = "profiling"))]
fn main() {
    eprintln!("build profile_corpus with --features profiling");
    std::process::exit(2);
}

use alkove_core::Focus;
use alkove_engine::Model;
use std::{fs, sync::Arc, time::Instant};

fn audio(name: &str) -> Vec<f32> {
    fs::read(format!("assets/focus_inputs/{name}.bin")).unwrap()
        .chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect()
}

fn main() {
    let model = Arc::new(Model::load(&fs::read(std::env::args().nth(1).unwrap()).unwrap()).unwrap());
    let (x, e, voice) = (audio("mixture"), audio("enroll"), audio("print"));
    let frames = &x[..x.len() / 256 * 256];
    let new_focus = |split: bool| {
        let mut f = Focus::new(&model).unwrap();
        f.set_threads(1);
        f.set_print(Some(&voice));
        if split { assert!(f.set_sample(Some(&e), false)); }
        f
    };
    for plan in model.plans() {
        println!("plan\t{}\t{}\t{}\t{}", plan.name, plan.steps(), plan.arena_len(), plan.state_len());
        if std::env::args().nth(2).as_deref() == Some("--describe") {
            for i in 0..plan.steps() {
                if matches!(plan.kind(i), "conv" | "gru" | "matmul") {
                    println!("{}\t{}\t{}", plan.name, i, plan.describe(i));
                }
            }
        }
    }
    if std::env::args().nth(2).as_deref() == Some("--describe") {
        return;
    }
    for split in [true, false] {
        let name = if split { "split" } else { "main" };
        let mut reference = new_focus(split);
        let mut y = vec![0.; frames.len()];
        for (i, o) in frames.chunks_exact(256).zip(y.chunks_exact_mut(256)) {
            reference.step(i, o);
        }
        assert_eq!(reference.splitting(), split);
        for round in 0..3 {
            let mut timed = new_focus(split);
            let mut check = vec![0.; y.len()];
            let start = Instant::now();
            for (i, o) in frames.chunks_exact(256).zip(check.chunks_exact_mut(256)) {
                timed.step(i, o);
            }
            let elapsed = start.elapsed().as_nanos();
            assert_eq!(check, y);
            println!("run\t{name}\t{round}\t{}\t{elapsed}", y.len() / 256);
            let mut f = new_focus(split);
            let s = f.profile_session(split);
            let n = s.plan().steps();
            let mut ns = vec![0_u128; n];
            for (i, o) in frames.chunks_exact(256).zip(y.chunks_exact(256)) {
                s.input_mut("audio").unwrap().copy_from_slice(i);
                for (idx, dur) in ns.iter_mut().enumerate() {
                    let t = Instant::now();
                    s.step(idx);
                    *dur += t.elapsed().as_nanos();
                }
                assert_eq!(s.output(if split { "user_out" } else { "audio_out" }).unwrap(), o);
            }
            for (idx, dur) in ns.iter().enumerate() {
                println!("op\t{name}\t{round}\t{idx}\t{}\t{dur}", s.plan().kind(idx));
            }
        }
    }
}

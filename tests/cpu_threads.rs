//! M4 step 13: CPU operations split their outputs between threads without changing any result.
//! Every kind of kernel runs with 1, 2, 3, 5 and the default number of threads on shapes large
//! enough to be split, with odd sizes, strided and broadcast operands and in-place views; the
//! results (and gradients) must have the same bytes for every count.

use std::sync::Mutex;

use homura::nn::Parameter;
use homura::nn::functional::{
    BatchNormOptions, Conv2dOptions, Conv2dPadding, MaxPool2dOptions, adaptive_avg_pool2d,
    batch_norm, conv2d, max_pool2d,
};
use homura::optim::{AdamW, Optimizer, Sgd};
use homura::{DType, Tensor};

/// The thread count is a process-wide setting: tests that change it run one at a time.
static THREADS: Mutex<()> = Mutex::new(());

/// Restores the process thread count on drop, even if a test panics.
struct RestoreThreads(usize);

impl Drop for RestoreThreads {
    fn drop(&mut self) {
        homura::set_num_threads(self.0);
    }
}

/// The thread counts to compare, the first being the reference.
fn counts() -> Vec<usize> {
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut counts = vec![1, 2, 3, 5, available.max(8)];
    counts.dedup();
    counts
}

/// The bytes of `tensors`, with their dtypes and shapes.
fn bytes(tensors: &[Tensor]) -> Vec<u8> {
    let named: Vec<(String, &Tensor)> = tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (format!("t{i}"), t))
        .collect();
    homura::save_safetensors_to_bytes(named.iter().map(|(n, t)| (n.as_str(), *t))).unwrap()
}

/// Runs `f` with every thread count and checks that the results have the same bytes.
fn same_bytes(what: &str, f: impl Fn() -> Vec<Tensor>) {
    let _lock = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = RestoreThreads(homura::num_threads());
    let mut reference = None;
    for n in counts() {
        homura::set_num_threads(n);
        assert_eq!(homura::num_threads(), n);
        let found = bytes(&f());
        match &reference {
            None => reference = Some(found),
            Some(r) => assert!(*r == found, "{what}: {n} threads give other bytes than 1"),
        }
    }
}

/// Values of `shape` in `dtype` with a few special values among them.
fn values(seed: u64, shape: &[usize], dtype: DType) -> Tensor {
    homura::manual_seed(seed);
    let t = homura::randn(shape.to_vec()) * 3.0;
    if dtype.is_floating_point() {
        let flat = t.reshape([-1]);
        let n = flat.shape()[0];
        for (i, v) in [(n / 3, f64::NAN), (n / 2, f64::INFINITY), (n - 1, -0.0)] {
            flat.narrow(0, i as i64, 1).fill_(v);
        }
        t.to(dtype)
    } else {
        t.to(dtype)
    }
}

const FLOATS: [DType; 4] = [DType::F32, DType::F64, DType::F16, DType::BF16];

#[test]
fn elementwise_results_do_not_depend_on_the_thread_count() {
    for dtype in FLOATS {
        let a = values(1, &[301, 333], dtype);
        let b = values(2, &[333], dtype);
        same_bytes(&format!("elementwise {dtype}"), || {
            let t = a.transpose(0, 1);
            let x = a.deep_clone();
            x.add_(&b);
            x.mul_(&x);
            let y = a.deep_clone();
            y.fill_(2.5);
            vec![
                &a + &b,
                (&t * 1.5).exp(),
                t.sigmoid(),
                a.maximum(&b),
                homura::where_(&a.greater(&b), &a, &b),
                x,
                y,
                a.to(DType::I32),
                t.contiguous(),
            ]
        });
    }
    for dtype in [DType::I64, DType::I16, DType::U8, DType::Bool] {
        let a = values(3, &[257, 401], dtype);
        let b = values(4, &[401], dtype);
        same_bytes(&format!("elementwise {dtype}"), || {
            let mut out = vec![a.equal(&b), a.transpose(0, 1).contiguous()];
            if dtype != DType::Bool {
                out.push(&a + &b);
                out.push(a.maximum(&b));
            }
            out
        });
    }
    // Empty tensors, scalars, and fused optimizer kernels (`ScaledAdd`, `Lerp`, `Addcmul`, `Addcdiv`).
    let empty = homura::zeros([0, 100]);
    let scalar = homura::tensor(3.5f32);
    same_bytes("empty and scalar", || {
        vec![
            &empty + 1.0,
            empty.sum_dim(1, false),
            &scalar + 2.0,
            scalar.softmax(0),
            adaptive_avg_pool2d(&homura::zeros([0, 3, 8, 8]), [4, 4]),
        ]
    });
    for dtype in FLOATS {
        let init_w = values(24, &[301, 333], dtype);
        let init_g = values(25, &[301, 333], dtype);
        same_bytes(&format!("fused optimizers {dtype}"), || {
            let p1 = Parameter::new(init_w.deep_clone());
            p1.set_grad(Some(init_g.deep_clone()));
            let mut sgd = Sgd::new(vec![p1.clone()], 0.01)
                .momentum(0.9)
                .weight_decay(0.01);
            sgd.step();
            sgd.step();
            let p2 = Parameter::new(init_w.deep_clone());
            p2.set_grad(Some(init_g.deep_clone()));
            let mut adamw = AdamW::new(vec![p2.clone()], 0.01);
            adamw.step();
            adamw.step();
            vec![p1.detach(), p2.detach()]
        });
    }
}

#[test]
fn matrix_products_do_not_depend_on_the_thread_count() {
    for dtype in [DType::F32, DType::F64, DType::F16, DType::I64] {
        let a = values(5, &[3, 77, 129], dtype);
        let b = values(6, &[3, 129, 65], dtype);
        let m = values(7, &[77, 65], dtype);
        // 301 * 333 = 100,233 >= 3 * GRAIN so `addr` splits across threads.
        let v1 = values(8, &[301], dtype);
        let v2 = values(9, &[333], dtype);
        let c = values(10, &[301, 333], dtype);
        same_bytes(&format!("matmul {dtype}"), || {
            let mut out = vec![
                a.matmul(&b),
                a.transpose(1, 2).contiguous().transpose(1, 2).matmul(&b),
                a.select(0, 1).matmul(&b.select(0, 2)),
                m.addmm(&a.select(0, 0), &b.select(0, 0), 2, 3),
                c.addr(&v1, &v2, 1, 1),
            ];
            if dtype.is_floating_point() {
                out.push(c.addr(&v1, &v2, 0.5, 2));
            }
            out
        });
    }
    // Summed batches: the gradient of a matrix broadcast over the batch.
    let a = values(11, &[7, 61, 93], DType::F32);
    let w = values(12, &[93, 47], DType::F32);
    same_bytes("matmul gradients", || {
        let (a, w) = (a.detach(), w.detach());
        a.requires_grad_(true);
        w.requires_grad_(true);
        a.matmul(&w).sum().backward();
        vec![a.grad().unwrap(), w.grad().unwrap()]
    });
}

#[test]
fn reductions_do_not_depend_on_the_thread_count() {
    for dtype in FLOATS {
        let a = values(13, &[300, 1001], dtype);
        same_bytes(&format!("reductions {dtype}"), || {
            let t = a.transpose(0, 1);
            vec![
                a.sum_dim(1, false),
                a.sum_dim(0, true),
                t.sum_dim(1, false),
                a.sum(),
                a.mean_dim(1, false),
                a.prod_dim(0, false),
                a.var_dim(1, 1, false),
                t.std_dim(1, 0, true),
                a.max_dim(1, false).values,
                a.max_dim(0, false).indices,
                a.argmax_dim(1, false),
                a.softmax(1),
                a.softmax(0),
                a.log_softmax(1),
                a.not_equal(&a).any_dim(1, false),
                a.not_equal(&a).all_dim(0, false),
            ]
        });
    }
    // The gradient of `prod` over zeros goes through the exclusive cumulative products.
    // 200 * 513 = 102,600 >= 3 * GRAIN so `exclusive_cumprod` splits across threads.
    let a = values(14, &[200, 513], DType::F64);
    a.narrow(1, 7, 3).fill_(0.0);
    same_bytes("prod gradient", || {
        let x = a.detach();
        x.requires_grad_(true);
        x.prod_dim(1, false).sum().backward();
        vec![x.grad().unwrap()]
    });
    let i = values(15, &[203, 509], DType::I32);
    same_bytes("integer reductions", || {
        vec![
            i.sum_dim(1, false),
            i.prod_dim(0, false),
            i.max_dim(0, true).values,
        ]
    });
}

#[test]
fn index_and_shape_kernels_do_not_depend_on_the_thread_count() {
    let a = values(16, &[4, 257, 129], DType::F32);
    let m2d = values(26, &[301, 333], DType::F32);
    let big_slices = values(27, &[3, 301, 333], DType::F32);
    homura::manual_seed(17);
    let index = homura::randint(0, 129, [4, 257, 90]);
    same_bytes("index and shape", || {
        vec![
            a.gather(2, &index),
            a.flip([0, 2]),
            a.transpose(1, 2).flip([1]),
            a.triu(1),
            a.transpose(1, 2).tril(-2),
            // 2-D `triu` / `tril`: 301 * 333 = 100,233 >= 3 * GRAIN.
            m2d.triu(5),
            m2d.transpose(0, 1).tril(-3),
            a.index_select(1, &homura::tensor(vec![5i64, 0, 256, 5])),
            // Each copied slice has 301 * 333 = 100,233 elements >= 3 * GRAIN.
            big_slices.index_select(0, &homura::tensor(vec![2i64, 0, 2])),
        ]
    });
    let x = values(18, &[37, 4097], DType::F32);
    same_bytes("unfold gradients", || {
        let mut out = vec![];
        for (size, step) in [(5, 2), (3, 3), (2, 5)] {
            let t = x.detach();
            t.requires_grad_(true);
            (t.unfold(1, size, step) * 1.25).sum().backward();
            out.push(t.grad().unwrap());
        }
        out
    });
}

#[test]
fn pooling_and_cnn_layers_do_not_depend_on_the_thread_count() {
    for dtype in [DType::F32, DType::F64, DType::BF16] {
        // 16 * 17 = 272 planes; stride 2 gives 21 * 19 = 399 output elements per plane, so
        // `max_pool2d_backward` has work = 108,528 >= 3 * GRAIN and splits across threads.
        let x = values(19, &[16, 17, 41, 37], dtype);
        same_bytes(&format!("pooling {dtype}"), || {
            let t = x.detach();
            t.requires_grad_(true);
            let options = MaxPool2dOptions {
                stride: Some([2, 2]),
                padding: [1, 1],
                ..MaxPool2dOptions::new([3, 3])
            };
            let y = max_pool2d(&t, options);
            let z = adaptive_avg_pool2d(&t, [5, 7]);
            (y.sum() + z.sum() * 3.0).backward();
            vec![y, z, t.grad().unwrap()]
        });
    }
    let x = values(20, &[4, 16, 23, 19], DType::F32);
    let w = values(21, &[24, 16, 3, 3], DType::F32);
    let (g, b) = (values(22, &[24], DType::F32), values(23, &[24], DType::F32));
    same_bytes("convolution and batch norm", || {
        let (t, w) = (x.detach(), w.detach());
        t.requires_grad_(true);
        w.requires_grad_(true);
        let options = Conv2dOptions {
            stride: [1, 1],
            padding: Conv2dPadding::Explicit([1, 1]),
            dilation: [1, 1],
            groups: 1,
        };
        let y = conv2d(&t, &w, None, options);
        let training = BatchNormOptions {
            training: true,
            ..Default::default()
        };
        let z = batch_norm(&y, None, None, Some(&g), Some(&b), training);
        (z.sin()).sum().backward();
        vec![y, z, t.grad().unwrap(), w.grad().unwrap()]
    });
}

#[test]
fn the_thread_count_is_positive() {
    let _lock = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = RestoreThreads(homura::num_threads());
    let message = std::panic::catch_unwind(|| homura::set_num_threads(0))
        .expect_err("no panic")
        .downcast::<String>()
        .map(|s| *s)
        .unwrap();
    assert_eq!(message, "set_num_threads expects a positive integer, got 0");
    assert!(homura::num_threads() >= 1);
    // Extreme values near `usize::MAX` must not overflow internal chunk/block arithmetic.
    let small = homura::ones([10, 10]);
    let big = homura::ones([300, 300]);
    for n in [usize::MAX / 4 + 1, usize::MAX] {
        homura::set_num_threads(n);
        assert_eq!(homura::num_threads(), n);
        assert_eq!(small.matmul(&small).sum().item::<f32>(), 1000.0);
        assert_eq!((&big + 1.0).sum().item::<f32>(), 180_000.0);
    }
}

/// `HOMURA_NUM_THREADS` sets the initial thread count when it is a positive integer, falls back
/// to available parallelism otherwise, and `1` starts no worker threads.
#[test]
fn homura_num_threads_env_var() {
    if std::env::var_os("HOMURA_TEST_ENV_CHILD").is_some() {
        let n = homura::num_threads();
        let a = homura::ones([300, 300]);
        assert_eq!((&a + 1.0).sum().item::<f32>(), 180_000.0);
        let expected: usize = std::env::var("HOMURA_TEST_ENV_EXPECT")
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(n, expected);
        #[cfg(target_os = "linux")]
        if expected == 1 {
            // With `HOMURA_NUM_THREADS=1`, no pool workers are spawned (only the test harness and
            // this test thread exist, none named `homura-cpu-*`).
            let has_worker = std::fs::read_dir("/proc/self/task")
                .unwrap()
                .filter_map(|e| e.ok())
                .filter_map(|e| std::fs::read_to_string(e.path().join("comm")).ok())
                .any(|name| name.starts_with("homura-cpu-"));
            assert!(!has_worker, "HOMURA_NUM_THREADS=1 spawned a pool worker");
        }
        return;
    }
    let exe = std::env::current_exe().unwrap();
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    let cases = [
        ("1", 1),
        ("3", 3),
        (" 4 ", 4),
        ("0", available),
        ("-2", available),
        ("abc", available),
    ];
    for (val, expected) in cases {
        let out = std::process::Command::new(&exe)
            .args(["--exact", "homura_num_threads_env_var", "--nocapture"])
            .env("HOMURA_TEST_ENV_CHILD", "1")
            .env("HOMURA_TEST_ENV_EXPECT", expected.to_string())
            .env("HOMURA_NUM_THREADS", val)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "HOMURA_NUM_THREADS={val:?} failed:\n{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}

/// Several threads reading the same tensors concurrently get the serial results bit for bit.
#[test]
fn shared_read_only_operations_give_the_serial_results() {
    let x = values(60, &[257, 257], DType::F32);
    let w = values(61, &[257, 129], DType::F32);
    let expected = bytes(&[x.matmul(&w), x.softmax(1), x.sum_dim(0, false)]);
    let (tx, rx) = std::sync::mpsc::channel();
    for _ in 0..6 {
        let (x, w, tx) = (x.clone(), w.clone(), tx.clone());
        std::thread::spawn(move || {
            for _ in 0..15 {
                let got = bytes(&[x.matmul(&w), x.softmax(1), x.sum_dim(0, false)]);
                tx.send(got).unwrap();
            }
        });
    }
    for got in join_all(rx, 90) {
        assert!(
            got == expected,
            "shared read-only result differed from serial"
        );
    }
}

/// Waits for `n` threads to report on `rx`, failing if they don't within a minute (a deadlock).
fn join_all(rx: std::sync::mpsc::Receiver<Vec<u8>>, n: usize) -> Vec<Vec<u8>> {
    (0..n)
        .map(|_| {
            rx.recv_timeout(std::time::Duration::from_secs(60))
                .expect("deadlock")
        })
        .collect()
}

#[test]
fn crossing_copies_do_not_deadlock() {
    let a = values(30, &[513, 257], DType::F32);
    let b = values(31, &[513, 257], DType::F32);
    let (tx, rx) = std::sync::mpsc::channel();
    for reverse in [false, true] {
        let (a, b, tx) = (a.clone(), b.clone(), tx.clone());
        std::thread::spawn(move || {
            for _ in 0..200 {
                if reverse {
                    a.copy_(&b);
                } else {
                    b.copy_(&a);
                }
            }
            tx.send(vec![]).unwrap();
        });
    }
    join_all(rx, 2);
}

/// Independent work on several threads gives the bits of the same work on one thread. (The
/// inputs are drawn first: the random number generator is shared.)
#[test]
fn concurrent_operations_give_the_serial_results() {
    let work = |x: &Tensor, w: &Tensor| {
        let y = x.matmul(w);
        y.add_(y.softmax(1));
        bytes(&[y.sum_dim(0, false), y])
    };
    let inputs: Vec<(Tensor, Tensor)> = (0..6)
        .map(|i| {
            let seed = 40 + 2 * i;
            (
                values(seed, &[129, 257], DType::F32),
                values(seed + 1, &[257, 65], DType::F32),
            )
        })
        .collect();
    let serial: Vec<Vec<u8>> = inputs.iter().map(|(x, w)| work(x, w)).collect();
    let (tx, rx) = std::sync::mpsc::channel();
    for (i, (x, w)) in inputs.into_iter().enumerate() {
        let tx = tx.clone();
        std::thread::spawn(move || {
            for _ in 0..20 {
                tx.send((i, work(&x, &w))).unwrap();
            }
        });
    }
    for _ in 0..120 {
        let (i, r) = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("deadlock");
        assert!(
            r == serial[i],
            "a concurrent result differs from the serial one"
        );
    }
}

/// Copies between the CPU and a GPU hold only the locks of their CPU storages: CPU work on other
/// tensors goes on meanwhile, and neither deadlocks.
#[cfg(feature = "rocm")]
#[test]
fn gpu_copies_run_beside_cpu_work() {
    let gpu = homura::Device::Rocm(0);
    let host = values(50, &[1024, 1024], DType::F32);
    let expected = bytes(&[host.deep_clone()]);
    let device = host.to(gpu);
    let (tx, rx) = std::sync::mpsc::channel();
    {
        let (device, host, tx) = (device.clone(), host.clone(), tx.clone());
        std::thread::spawn(move || {
            for _ in 0..50 {
                let back = device.to(homura::Device::Cpu);
                host.copy_(&back);
                let up = back.to(gpu);
                device.copy_(&up);
            }
            tx.send(bytes(&[host.deep_clone()])).unwrap();
        });
    }
    {
        let tx = tx.clone();
        std::thread::spawn(move || {
            let x = values(51, &[300, 300], DType::F32);
            let mut r = vec![];
            for _ in 0..50 {
                r = bytes(&[x.matmul(&x)]);
            }
            tx.send(r).unwrap();
        });
    }
    join_all(rx, 2);
    assert!(bytes(&[host.deep_clone()]) == expected);
}

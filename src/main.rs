use timeseries::autocorrelation;

fn main() {
    let data: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let lag: usize = 1;
    let result: f64 = autocorrelation::autocorrelation(&data, lag);
    println!("Autocorrelation (lag {}): {}", lag, result);
}
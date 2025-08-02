use timeseries::autocorrelation;
use timeseries::stationarity; 

fn main() {
    let data: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let lag: usize = 1;
    let result: f64 = autocorrelation::autocorrelation(&data, lag);
    println!("Autocorrelation (lag {}): {}", lag, result);

    let window_size: usize = 3;
    let stationary: bool = stationarity::check_stationarity(&data, window_size);
    println!("Is the time series stationary with window size {}: {}", window_size, stationary);
}


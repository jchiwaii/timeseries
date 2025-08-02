// This module provides a function to calculate the autocorrelation of a time series data.

use std::f64;

fn mean(data :&Vec<f64>) -> f64 {
    let sum: f64 = data.iter().sum();
    sum / data.len() as f64
}

pub fn autocorrelation(data: &Vec<f64>, lag: usize) -> f64 {
    let n = data.len();

    if n == 0 {
        return f64::NAN;
    }

    if lag >= n {
        panic!("Lag is out of bounds");
    }

    let mean_value = mean(data);
    let mut numerator = 0.0;
    let mut denominator = 0.0;

    for i in 0..(n - lag) {
        numerator += (data[i] - mean_value) * (data[i + lag] - mean_value);
    }

    for i in 0..n {
        denominator += (data[i] - mean_value).powi(2);
    }
    
    if denominator == 0.0 {
        return f64::NAN; 
    }

    numerator / denominator
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_autocorrelation() {
        let data: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let lag: usize = 1;
        let result = autocorrelation(&data, lag);
        assert!((result - 0.4).abs() < 1e-6, "Expected autocorrelation to be approximately 0.4");
    }
    #[test]
    fn test_autocorrelation_zero_variance() {
        let data: Vec<f64> = vec![1.0, 1.0, 1.0, 1.0, 1.0];
        let lag: usize = 1;
        let result = autocorrelation(&data, lag);
        assert!(result.is_nan(), "Expected autocorrelation to be NaN for zero variance data");
    }
    #[test]
    fn test_autocorrelation_out_of_bounds() {
        let data: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let lag: usize = 5;
        let result = std::panic::catch_unwind(|| {
            autocorrelation(&data, lag);
        });
        assert!(result.is_err(), "Expected panic for out of bounds lag");
    }
    #[test]
    fn test_autocorrelation_empty_data() {
        let data: Vec<f64> = vec![];
        let lag: usize = 0; // Lag is irrelevant for empty data
        let result = autocorrelation(&data, lag);
        assert!(result.is_nan(), "Expected autocorrelation to be NaN for empty data");
    }
}   
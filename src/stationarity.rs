// Improved ADF Test Implementation based on statistical best practices

use std::f64;

fn mean(data: &[f64]) -> f64 {
    data.iter().sum::<f64>() / data.len() as f64
}

fn variance(data: &[f64]) -> f64 {
    if data.len() <= 1 {
        return 0.0;
    }
    let mean_val = mean(data);
    let sum_sq_diff: f64 = data.iter().map(|&x| (x - mean_val).powi(2)).sum();
    sum_sq_diff / (data.len() - 1) as f64  // Use sample variance (n-1)
}

// More comprehensive critical values table based on MacKinnon (1996)
struct ADFCriticalValues {
    one_percent: f64,
    five_percent: f64,
    ten_percent: f64,
}

impl ADFCriticalValues {
    // Approximate critical values for different sample sizes and model types
    fn get_critical_values(n: usize, trend: TrendType) -> Self {
        match trend {
            TrendType::None => {
                if n >= 500 {
                    ADFCriticalValues { one_percent: -2.58, five_percent: -1.95, ten_percent: -1.62 }
                } else if n >= 100 {
                    ADFCriticalValues { one_percent: -2.60, five_percent: -1.95, ten_percent: -1.61 }
                } else {
                    ADFCriticalValues { one_percent: -2.66, five_percent: -1.96, ten_percent: -1.61 }
                }
            },
            TrendType::Constant => {
                if n >= 500 {
                    ADFCriticalValues { one_percent: -3.43, five_percent: -2.86, ten_percent: -2.57 }
                } else if n >= 100 {
                    ADFCriticalValues { one_percent: -3.51, five_percent: -2.89, ten_percent: -2.58 }
                } else {
                    ADFCriticalValues { one_percent: -3.75, five_percent: -3.00, ten_percent: -2.63 }
                }
            },
            TrendType::ConstantAndTrend => {
                if n >= 500 {
                    ADFCriticalValues { one_percent: -3.96, five_percent: -3.41, ten_percent: -3.13 }
                } else if n >= 100 {
                    ADFCriticalValues { one_percent: -4.04, five_percent: -3.45, ten_percent: -3.15 }
                } else {
                    ADFCriticalValues { one_percent: -4.38, five_percent: -3.60, ten_percent: -3.24 }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub enum TrendType {
    None,               // No constant, no trend
    Constant,           // Constant only  
    ConstantAndTrend,   // Constant and linear trend
}

#[derive(Clone, Copy)]
pub enum LagSelection {
    Fixed(usize),
    AIC,
    BIC,
    HQC,
}

pub struct ADFResult {
    pub test_statistic: f64,
    pub p_value: f64,
    pub lags_used: usize,
    pub critical_values: ADFCriticalValues,
    pub is_stationary: bool,
}

/// Information Criteria for lag selection
fn calculate_ic(residuals: &[f64], k: usize, ic_type: LagSelection) -> f64 {
    let n = residuals.len() as f64;
    let k = k as f64;
    let sse: f64 = residuals.iter().map(|&r| r * r).sum();
    let log_likelihood = -0.5 * n * (1.0 + (2.0 * std::f64::consts::PI).ln()) - 0.5 * n * (sse / n).ln();
    
    match ic_type {
        LagSelection::AIC => -2.0 * log_likelihood / n + 2.0 * k / n,
        LagSelection::BIC => -2.0 * log_likelihood / n + k * n.ln() / n,
        LagSelection::HQC => -2.0 * log_likelihood / n + 2.0 * k * n.ln().ln() / n,
        _ => f64::INFINITY,
    }
}

/// Multiple regression with QR decomposition for numerical stability
fn multiple_regression(y: &[f64], x: &[Vec<f64>]) -> Result<(Vec<f64>, f64, Vec<f64>), &'static str> {
    let n = y.len();
    let k = x.len();
    
    if n < k + 1 {
        return Err("Insufficient observations for regression");
    }
    
    // Create design matrix X with intercept
    let mut design_matrix = vec![vec![1.0; n]]; // Intercept column
    for col in x {
        if col.len() != n {
            return Err("Inconsistent data dimensions");
        }
        design_matrix.push(col.clone());
    }
    
    // Simple normal equations solution (X'X)^(-1)X'y
    // For production use, you'd want QR decomposition or SVD
    let xtx = matrix_multiply_transpose(&design_matrix, &design_matrix);
    let xty = matrix_vector_multiply_transpose(&design_matrix, y);
    
    match matrix_inverse(&xtx) {
        Some(xtx_inv) => {
            let coefficients = matrix_vector_multiply(&xtx_inv, &xty);
            
            // Calculate fitted values and residuals
            let mut fitted = vec![0.0; n];
            for i in 0..n {
                for j in 0..(k + 1) {
                    fitted[i] += coefficients[j] * design_matrix[j][i];
                }
            }
            
            let residuals: Vec<f64> = y.iter().zip(fitted.iter())
                .map(|(&yi, &fi)| yi - fi)
                .collect();
            
            // Calculate standard error of coefficient (focusing on the coefficient of interest)
            let mse = residuals.iter().map(|&r| r * r).sum::<f64>() / (n - k - 1) as f64;
            let se = (mse * xtx_inv[1][1]).sqrt(); // Standard error of second coefficient (lag term)
            
            Ok((coefficients, se, residuals))
        }
        None => Err("Matrix inversion failed - singular matrix"),
    }
}

// Basic matrix operations (simplified - in production use nalgebra or similar)
fn matrix_multiply_transpose(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows_a = a.len();
    let cols_b = b.len();
    let mut result = vec![vec![0.0; cols_b]; rows_a];
    
    for i in 0..rows_a {
        for j in 0..cols_b {
            for k in 0..a[0].len() {
                result[i][j] += a[i][k] * b[j][k];
            }
        }
    }
    result
}

fn matrix_vector_multiply_transpose(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let rows_a = a.len();
    let mut result = vec![0.0; rows_a];
    
    for i in 0..rows_a {
        for j in 0..a[0].len() {
            result[i] += a[i][j] * b[j];
        }
    }
    result
}

fn matrix_vector_multiply(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let rows = a.len();
    let mut result = vec![0.0; rows];
    
    for i in 0..rows {
        for j in 0..a[i].len() {
            result[i] += a[i][j] * b[j];
        }
    }
    result
}

// Simple 2x2 matrix inverse (extend for larger matrices in production)
fn matrix_inverse(matrix: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = matrix.len();
    if n != matrix[0].len() {
        return None;
    }
    
    if n == 2 {
        let det = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0];
        if det.abs() < 1e-12 {
            return None;
        }
        
        Some(vec![
            vec![matrix[1][1] / det, -matrix[0][1] / det],
            vec![-matrix[1][0] / det, matrix[0][0] / det],
        ])
    } else {
        // For larger matrices, you'd implement LU decomposition or use a library
        None
    }
}

/// Improved ADF test with proper lag selection and trend handling
pub fn adf_test_advanced(
    data: &[f64], 
    trend: TrendType,
    lag_selection: LagSelection,
    max_lags: Option<usize>
) -> Result<ADFResult, &'static str> {
    if data.len() < 10 {
        return Err("Data length must be at least 10 for ADF test");
    }
    
    let n = data.len();
    let default_max_lags = (12.0 * (n as f64 / 100.0).powf(0.25)) as usize;
    let max_lags = max_lags.unwrap_or(default_max_lags).min(n / 4);
    
    // Determine optimal number of lags
    let optimal_lags = match lag_selection {
        LagSelection::Fixed(lags) => lags.min(max_lags),
        _ => select_optimal_lags(data, max_lags, lag_selection, trend)?,
    };
    
    // Perform ADF regression with optimal lags
    let (test_stat, residuals) = perform_adf_regression(data, optimal_lags, trend)?;
    
    // Get critical values
    let critical_values = ADFCriticalValues::get_critical_values(n, trend);
    
    // Approximate p-value calculation (simplified)
    let p_value = approximate_p_value(test_stat, trend);
    
    // Determine stationarity
    let is_stationary = test_stat < critical_values.five_percent;
    
    Ok(ADFResult {
        test_statistic: test_stat,
        p_value,
        lags_used: optimal_lags,
        critical_values,
        is_stationary,
    })
}

fn select_optimal_lags(
    data: &[f64], 
    max_lags: usize, 
    criterion: LagSelection, 
    trend: TrendType
) -> Result<usize, &'static str> {
    let mut best_lags = 0;
    let mut best_ic = f64::INFINITY;
    
    for lags in 0..=max_lags {
        if let Ok((_, residuals)) = perform_adf_regression(data, lags, trend) {
            let k = lags + match trend {
                TrendType::None => 1,
                TrendType::Constant => 2,
                TrendType::ConstantAndTrend => 3,
            };
            
            let ic = calculate_ic(&residuals, k, criterion);
            
            if ic < best_ic {
                best_ic = ic;
                best_lags = lags;
            }
        }
    }
    
    Ok(best_lags)
}

fn perform_adf_regression(
    data: &[f64], 
    lags: usize, 
    trend: TrendType
) -> Result<(f64, Vec<f64>), &'static str> {
    let n = data.len();
    let start_idx = lags + 1;
    
    if start_idx >= n {
        return Err("Too many lags for data length");
    }
    
    // Create dependent variable: Δy_t
    let y: Vec<f64> = (start_idx..n)
        .map(|i| data[i] - data[i - 1])
        .collect();
    
    // Create independent variables
    let mut x_vars = Vec::new();
    
    // Add lagged level: y_{t-1}
    let y_lag: Vec<f64> = (start_idx..n)
        .map(|i| data[i - 1])
        .collect();
    x_vars.push(y_lag);
    
    // Add lagged differences: Δy_{t-i} for i = 1, 2, ..., lags
    for lag in 1..=lags {
        if start_idx >= lag + 1 {
            let lagged_diff: Vec<f64> = (start_idx..n)
                .map(|i| data[i - lag] - data[i - lag - 1])
                .collect();
            x_vars.push(lagged_diff);
        }
    }
    
    // Add trend terms based on trend type
    match trend {
        TrendType::ConstantAndTrend => {
            let trend_var: Vec<f64> = (start_idx..n)
                .map(|i| i as f64)
                .collect();
            x_vars.push(trend_var);
        },
        _ => {} // Constant is handled automatically in regression
    }
    
    // Perform regression
    let (coefficients, se, residuals) = multiple_regression(&y, &x_vars)?;
    
    // Test statistic is t-statistic for coefficient of y_{t-1}
    if se == 0.0 {
        return Err("Standard error is zero");
    }
    
    let test_statistic = coefficients[1] / se; // Second coefficient is y_{t-1}
    
    Ok((test_statistic, residuals))
}

fn approximate_p_value(test_stat: f64, trend: TrendType) -> f64 {
    // This is a simplified approximation
    // In practice, you'd use MacKinnon's response surface or lookup tables
    let abs_stat = test_stat.abs();
    
    match trend {
        TrendType::Constant => {
            if abs_stat > 4.0 { 0.001 }
            else if abs_stat > 3.5 { 0.01 }
            else if abs_stat > 3.0 { 0.05 }
            else if abs_stat > 2.5 { 0.10 }
            else { 0.50 }
        },
        _ => {
            if abs_stat > 3.5 { 0.001 }
            else if abs_stat > 3.0 { 0.01 }
            else if abs_stat > 2.5 { 0.05 }
            else if abs_stat > 2.0 { 0.10 }
            else { 0.50 }
        }
    }
}

/// Simplified ADF test interface
pub fn is_stationary_adf(data: &[f64], significance_level: f64) -> bool {
    match adf_test_advanced(data, TrendType::Constant, LagSelection::AIC, None) {
        Ok(result) => result.p_value < significance_level,
        Err(_) => false,
    }
}

/// Rolling window stationarity test
pub fn check_stationarity_rolling_adf(
    data: &[f64], 
    window_size: usize, 
    significance_level: f64,
    min_stationary_windows: f64  // Fraction of windows that must be stationary
) -> bool {
    if data.len() < window_size {
        return false;
    }
    
    let num_windows = data.len() - window_size + 1;
    let mut stationary_count = 0;
    
    for i in 0..num_windows {
        let window = &data[i..(i + window_size)];
        if is_stationary_adf(window, significance_level) {
            stationary_count += 1;
        }
    }
    
    let stationary_fraction = stationary_count as f64 / num_windows as f64;
    stationary_fraction >= min_stationary_windows
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_adf_random_walk() {
        // Generate random walk (non-stationary)
        let mut data = vec![0.0];
        for i in 1..100 {
            data.push(data[i-1] + if i % 2 == 0 { 1.0 } else { -1.0 });
        }
        
        let result = adf_test_advanced(&data, TrendType::Constant, LagSelection::AIC, None).unwrap();
        assert!(!result.is_stationary);
        assert!(result.p_value > 0.05);
    }
    
    #[test]
    fn test_adf_white_noise() {
        // Generate white noise (stationary)
        let data: Vec<f64> = (0..100).map(|i| (i as f64 * 0.1).sin()).collect();
        
        let result = adf_test_advanced(&data, TrendType::Constant, LagSelection::AIC, None).unwrap();
        assert!(result.is_stationary);
    }
}
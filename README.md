# Poisson Penalized Regression
STAT 607 final project devising Poisson Penalized Regression with Elastic Net penalty


Example: 
```{r}
set.seed(42)
n <- 100   # total number of observation
p <- 6    # total number of predictors
beta_0_true <- 0.5  # true intercept value
beta_slopes_true <- c(0.2, -0.6, 0, 0.9, 0.4, 0) # true coefficient (slope) values

# Simulate X from Standard Normal distribution
X_sim <- matrix(rnorm(n * p), nrow = n, ncol = p)

# Simulate Y from Poisson distribution
Y_sim <- rpois(n, lambda = exp(beta_0_true + X_sim %*% beta_slopes_true))

# Fit to the algorithm with pre-selected alpha values
fit <- poisson_elastic_net(X = X_sim, Y = Y_sim, alpha1 = 1.5, alpha2 = 0.5)

# Check convergence
cat("Converged:", fit$converged, "| Iterations:", fit$iterations,
    "| Monotone:", fit$monotone_decreasing, "\n")
cat("Final objective:", round(fit$objective_value, 6), "\n\n")
fit$beta
```

Expected output: 
```text
Converged: TRUE | Iterations: 14 | Monotone: TRUE 
Final objective: -314.8381 

(Intercept)       beta_1       beta_2       beta_3       beta_4       beta_5 
 0.525854124  0.263884555 -0.598119551 -0.001835936  0.767423079  0.453412158 
      beta_6 
 0.065861640 
```

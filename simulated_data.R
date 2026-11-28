set.seed(42)
n <- 150
p <- 6
X_sim <- matrix(rnorm(n * p), nrow = n, ncol = p)
beta_0_true <- 0.5
beta_slopes_true <- c(0.8, -0.6, 0, 0, 0.4, 0)

Y_sim <- rpois(n, lambda = exp(beta_0_true + X_sim %*% beta_slopes_true))

fit <- poisson_elastic_net(X = X_sim, Y = Y_sim, alpha1 = 1.5, alpha2 = 0.5, eps = 1e-6)
print(fit)

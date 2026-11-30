source("poisson_penalized_regression.R")
source("grid_search_and_cv_for_alphas.R")

p <- 6
beta_0_true <- 0.5
beta_slopes_true <- c(0.8, -0.6, 0, 0, 0.4, 0)

# n = 1,000
set.seed(42)
n1 <- 1000
X_sim1 <- matrix(rnorm(n1 * p), nrow = n1, ncol = p)
Y_sim1 <- rpois(n1, lambda = exp(beta_0_true + X_sim1 %*% beta_slopes_true))
times1 <- system.time(poisson_elastic_net(X = X_sim1, Y = Y_sim1, alpha1 = 1.5, alpha2 = 0.5))
times1

# Double n (n = 2,000)
set.seed(42)
n2 <- 2000
X_sim2 <- matrix(rnorm(n2 * p), nrow = n2, ncol = p)
Y_sim2 <- rpois(n2, lambda = exp(beta_0_true + X_sim2 %*% beta_slopes_true))
times2 <- system.time(poisson_elastic_net(X = X_sim2, Y = Y_sim2, alpha1 = 1.5, alpha2 = 0.5))
times2

# Quadruple n (n = 4,000)
set.seed(42)
n4 <- 4000
X_sim4 <- matrix(rnorm(n4 * p), nrow = n4, ncol = p)
Y_sim4 <- rpois(n4, lambda = exp(beta_0_true + X_sim4 %*% beta_slopes_true))
times4 <- system.time(poisson_elastic_net(X = X_sim4, Y = Y_sim4, alpha1 = 1.5, alpha2 = 0.5))
times4


# Parameter scaling
n <- 5000
beta_0_true <- 0.5
active_slopes <- c(0.8, -0.6, 0, 0, 0.4, 0)

# p = 50
set.seed(42)
p1 <- 50
beta_slopes1 <- c(active_slopes, rep(0, p1 - length(active_slopes)))
X_sim1 <- matrix(rnorm(n * p1), nrow = n, ncol = p1)
Y_sim1 <- rpois(n, lambda = exp(beta_0_true + X_sim1 %*% beta_slopes1))
times_p1 <- system.time(poisson_elastic_net(X = X_sim1, Y = Y_sim1, alpha1 = 1.5, alpha2 = 0.5))
times_p1

# Double p (p = 100)
set.seed(42)
p2 <- 100
beta_slopes2 <- c(active_slopes, rep(0, p2 - length(active_slopes)))
X_sim2 <- matrix(rnorm(n * p2), nrow = n, ncol = p2)
Y_sim2 <- rpois(n, lambda = exp(beta_0_true + X_sim2 %*% beta_slopes2))
times_p2 <- system.time(poisson_elastic_net(X = X_sim2, Y = Y_sim2, alpha1 = 1.5, alpha2 = 0.5))
times_p2

# Quadruple p (p = 200)
set.seed(42)
p4 <- 200
beta_slopes4 <- c(active_slopes, rep(0, p4 - length(active_slopes)))
X_sim4 <- matrix(rnorm(n * p4), nrow = n, ncol = p4)
Y_sim4 <- rpois(n, lambda = exp(beta_0_true + X_sim4 %*% beta_slopes4))
times_p4 <- system.time(poisson_elastic_net(X = X_sim4, Y = Y_sim4, alpha1 = 1.5, alpha2 = 0.5))
times_p4


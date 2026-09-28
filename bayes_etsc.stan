// logreg.stan
data {
  int<lower=1> N;
  int<lower=1> P;
  matrix[N, P]  X;
  array[N] int<lower=0,upper=1> y;

  int<lower=1>  N_test;
  matrix[N_test, P] X_test;

  real<lower=0> sigma;   // escala del prior Normal(0, sigma) sobre beta
}
parameters {
  real        alpha;
  vector[P]   beta;
}
model {
  alpha ~ normal(0, 5);
  beta  ~ normal(0, sigma);
  y     ~ bernoulli_logit(alpha + X * beta);
}
generated quantities {
  vector[N_test] p_test;
  for (n in 1:N_test)
    p_test[n] = inv_logit(alpha + dot_product(X_test[n], beta));
}
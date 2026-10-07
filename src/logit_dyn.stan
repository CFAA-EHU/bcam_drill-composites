data {
    int<lower=0> N;
    int<lower=0> D;
    matrix[N, D] X;
    array[N] int<lower=0,upper=1> y;
    real<lower=0> prior_sd;
}
parameters {
    vector[D] beta;
    real alpha;
}
model {
    beta  ~ normal(0, prior_sd);
    alpha ~ normal(0, prior_sd);
    y ~ bernoulli_logit(X * beta + alpha);
}
data {
    int<lower=1> N; // number of observations
    int<lower=1> K; // number of predictors
    matrix[N, K] X; // predictor matrix
    array[N] int<lower=0,upper=1> y; // binary outcome
}

parameters {
    vector[K] beta; // regression coefficients
    real bias_sc; // intercept
    real<lower=0> sigma; // standard deviation for the prior on beta
}

transformed parameters {
    real<lower=0> bias = bias_sc*dot_self(beta);
}

model {
    // Priors
    sigma ~ exponential(0.1);
    beta ~ normal(0, sigma);
    bias_sc ~ normal(0, 1.);

    // Likelihood
    y ~ bernoulli_logit(X * beta + bias);
}

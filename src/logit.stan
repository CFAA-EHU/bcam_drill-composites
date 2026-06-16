data {
    int<lower=1> N; // number of observations
    int<lower=1> K; // number of predictors
    matrix[N, K] X; // predictor matrix
    array[N] int<lower=0,upper=1> y; // binary outcome
}

parameters {
    vector[K] beta; // regression coefficients
}

model {
    // Priors
    beta ~ normal(0, 5); // weakly informative prior for coefficients

    // Likelihood
    y ~ bernoulli_logit(X * beta);
}

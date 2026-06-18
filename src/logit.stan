data {
    int<lower=1> N; // number of observations
    int<lower=1> K; // number of predictors
    matrix[N, K] X; // predictor matrix
    array[N] int<lower=0,upper=1> y; // binary outcome
}

parameters {
    real<lower=0> z;
    unit_vector[K] theta;
    real trans;
    // vector[K] beta; // regression coefficients
    // real bias;
}

transformed parameters {
    vector[K] beta = sqrt(z) * theta;
    real bias = sqrt(z) * trans;
}

model {
    // Priors
    z ~ gamma(1/2., 0.5/(1^2));
    trans ~ normal(0, 1);
    // beta ~ normal(0, 1);
    // bias ~ normal(0, 1);

    // Likelihood
    y ~ bernoulli_logit(X * beta + bias);
}

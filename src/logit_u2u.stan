data {
    int<lower=2> n_tools; // number of tools
    int<lower=1> N; // number of observations
    int<lower=1> K; // number of predictors
    array[n_tools] matrix[N, K] X; // predictor matrix
    array[n_tools, N] int<lower=0,upper=1> y; // binary outcome
}

parameters {
    vector[K] beta_mean;
    real<lower=0> beta_sd;

    real trans_mean;
    real<lower=0> trans_sd;

    array[n_tools] vector[K] beta; // regression coefficients
    array[n_tools] real trans;
}

transformed parameters {
    array[n_tools] real bias;
    for (t in 1:n_tools) {
        bias[t] = sqrt(dot_self(beta[t])) * trans[t];
    }
}

model {
    // Priors
    beta_mean ~ normal(0, 1);
    beta_sd ~ exponential(5);

    trans_mean ~ normal(0, 1);
    trans_sd ~ exponential(5);

    beta ~ normal(beta_mean, beta_sd);
    trans ~ normal(trans_mean, trans_sd);

    // Likelihood
    for (t in 1:n_tools) {
        y[t] ~ bernoulli_logit(X[t] * beta[t] + bias[t]);
    }
}

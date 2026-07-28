data {
    int<lower=1> N; // number of observations
    int<lower=1> K; // number of predictors
    matrix[N, K] X; // predictor matrix
    array[N] int<lower=0,upper=1> y; // binary outcome
}

parameters {
    vector[K] beta; // regression coefficients
    real trans;
}

transformed parameters {
    real bias = sqrt(dot_self(beta)) * trans;
}

model {
    // Priors
    beta ~ normal(0, 1);
    trans ~ normal(0, 1);

    // Likelihood
    y ~ bernoulli_logit(X * beta + bias);
}

generated quantities {

    vector[N] eta;
    vector[N] p;
    vector[N] odds;

    for (n in 1:N) {

        eta[n] = X[n] * beta + bias;

        p[n] = inv_logit(eta[n]);

        odds[n] = exp(eta[n]);

    }

}
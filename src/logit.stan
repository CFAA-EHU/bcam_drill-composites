data {
    int<lower=1> N; // number of observations
    int<lower=1> K; // number of predictors
    matrix[N, K] X; // predictor matrix
    array[N] int<lower=0,upper=1> y; // binary outcome
}

parameters {
    real<lower=0> r;
    vector[K] theta_;
    real trans;
}

transformed parameters {
    vector[K] beta;
    {
        vector[K] theta;
        if (dot_self(theta_) > 1e-8) {
            theta = theta_ / sqrt(dot_self(theta_));
        } else {
            theta = rep_vector(0, K);
            theta[0] = 1.;
        }
        beta = r * theta;
    }

    real bias = r * trans;
}

model {
    // Priors
    r ~ weibull(2., 1.);
    theta_ ~ normal(0, 1);
    trans ~ normal(0, 1);

    // Likelihood
    y ~ bernoulli_logit(X * beta + bias);
}

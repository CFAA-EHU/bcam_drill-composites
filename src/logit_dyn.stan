data {
    int<lower=1> N;
    int<lower=1> K;
    matrix[N, K] X;
    array[N] int<lower=0,upper=1> y;

    vector[K] beta_mu;
    vector<lower=0>[K] beta_sigma;
}

parameters {
    vector[K] beta;
    //real trans;
    real bias;
}

transformed parameters {
    //real bias = sqrt(dot_self(beta)) * trans;
}

model {
    beta ~ normal(beta_mu, beta_sigma);
    //trans ~ normal(0, 1);
    bias ~ normal(0, 2);

    y ~ bernoulli_logit(X * beta + bias);
}
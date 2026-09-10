data {
    int<lower=1> N;
    int<lower=1> K;
    matrix[N, K] X;
    array[N] int<lower=0,upper=1> y;
    vector[K] beta_mu;
    vector<lower=0>[K] beta_sigma;
    real bias_mu;              
    real<lower=0> bias_sigma;  
}

parameters {
    vector[K] beta;
    real bias;
}


model {
    beta ~ normal(beta_mu, beta_sigma);
    bias ~ normal(bias_mu, bias_sigma); 
    y ~ bernoulli_logit(X * beta + bias);
}
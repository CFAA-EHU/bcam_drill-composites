data {
    int<lower=1> N;
    int<lower=1> K;

    matrix[N,K] X;
    array[N] int<lower=0,upper=1> y;

    int<lower=1> T;
    int<lower=1> H;

    array[N] int<lower=1,upper=T> tool_idx;
    array[N] int<lower=1,upper=H> hole_idx;

    array[H] int<lower=1,upper=T> hole_to_tool;
}

parameters {
    vector[K] beta;
    vector[T] alpha_raw;      // antes: alpha
    vector[H] gamma_raw;      // antes: gamma
    real<lower=0> sigma_alpha;
    real<lower=0> sigma_gamma;
}

transformed parameters {
    vector[T] alpha = sigma_alpha * alpha_raw;
    vector[H] gamma;
    for (h in 1:H)
        gamma[h] = alpha[hole_to_tool[h]] + sigma_gamma * gamma_raw[h];
}

model {
    beta ~ normal(0, 1);
    sigma_alpha ~ exponential(2);
    sigma_gamma ~ exponential(2);

    alpha_raw ~ normal(0, 1);
    gamma_raw ~ normal(0, 1);

    y ~ bernoulli_logit(X * beta + gamma[hole_idx]);
}
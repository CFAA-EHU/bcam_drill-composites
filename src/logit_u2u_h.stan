data {
    int<lower=1> N;                          // Número de observaciones
    int<lower=1> K;                          // Número de predictores

    matrix[N, K] X;                          // Variables explicativas
    array[N] int<lower=0,upper=1> y;         // Respuesta binaria

    int<lower=1> T;                          // Número de herramientas
    array[N] int<lower=1,upper=T> tool_idx;  // Herramienta de cada observación
}

parameters {
    vector[K] beta;          // Efectos fijos

    vector[T] alpha_raw;     // Efectos aleatorios estandarizados
    real<lower=0> sigma_alpha;
}

transformed parameters {
    vector[T] alpha;

    alpha = sigma_alpha * alpha_raw;
}

model {

    // Priors
    beta ~ normal(0, 1);
    sigma_alpha ~ exponential(2);
    alpha_raw ~ normal(0, 1);

    // Likelihood
    y ~ bernoulli_logit(
        X * beta + alpha[tool_idx]
    );
}
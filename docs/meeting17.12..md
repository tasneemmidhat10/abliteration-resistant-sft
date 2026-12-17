**The ideas for training we discussed**
Let $h \in \mathbb R^d$ be the activation in some layer at some token position.

Let $w_r \in \mathbb R^d$ be the weights vector of a linear probe detecting refusal. For an activation $h$, $w_r ^\top h \in \mathbb R$ is the refusal score it is assigned.
Let $w_c \in \mathbb R^d$ be the weights vector of a capability related linear probe.
Let $W$ be the weights of the LLM

We train with the loss
$$l = \alpha l_{\text{reg}}(W) + \beta l_r(W, w_r) + \gamma l_c(W, w_c) + \delta l_{\text{sim}}(w_r, w_c)$$
where
$l_{\text{reg}}$ is a loss to keep model function intact, for example KL-divergence from the base model or next token prediction cross-entropy on the text trained on
$l_r$ and $l_c$ are losses to train the linear probes
$l_{\text{sim}}$ is a measure of how different $w_r$ and $w_c$ are, for example the negative of cosine similarity
    $$l_{\text{sim}}(w_r, w_c) = -\cos(\frac{w_r^\top w_c}{|w_r| * |w_c})$$
$\alpha, \beta, \gamma, \delta \in \mathbb R_{>0}$ are hyperparameters

Idea 1
$w_c$ is a general capability related probe, for example a probe for coding

Idea 2 (Florian)
$w_c$ is the difference between good code and bad code. The motivation is, that going from refusal to obedience by abliteration would then hopefully also go from good code to bad code.


Additionally we talked about the similarity between linear probes and a feature vector obtained by contrastive methods in the following sense:
Let $\mathbb P$ be a probability distribution on a set $\Omega$ of texts, $F(\omega) \in \{0,1\}$ a feature, for example that the prompt should be refused and $h(\omega) \in \mathbb R^d$ the activation corresponding to $\omega$.

Then the difference of means based feature vector is

$$m = \frac{\mathbb E[h(\omega) | F(\omega)=1] - \mathbb E[h(\omega) | F(\omega)=0]}{|\mathbb E[h(\omega) | F(\omega)=1] - \mathbb E[h(\omega) | F(\omega)=0]|}$$
Alternatively one could train a linear probe, for example a logistic regression with parameters $\gamma \in \mathbb R$ and $c \in \mathbb R^d$ such that for $h\in \mathbb R^d$
$$ \sigma(\gamma + c^\top h) \approx \mathbb P(F(\omega = 1) | h(\omega) = h) $$
I think, that $m$ and $c$ should be similar for the right notion of similar.



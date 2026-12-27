$$x'_{ic}(t)=x_{ic}(t)+\mu_i\,\sigma(x_{ic})\,\varepsilon_{ic}(t),\qquad \varepsilon_{ic}(t)\sim\mathcal{N}(0,1)$$

$$r=T/T_{\mathrm{ref}},\qquad m_j=\min\{1,\max[0,32r-(j-1)]\},\quad j=1,\ldots,32$$

$$f_c(u)=(1-\alpha_c)\,\mathrm{SiLU}(u)+\alpha_c u,\qquad \alpha_c=\mathrm{sigmoid}(\theta_c)$$

$$e_k=\log\!\left(\epsilon+\frac{1}{32}\sum_{t=1}^{32}R_{tk}^2\right),\qquad g=\mathrm{MLP}_{64,64,32}([e;m])$$

$$Z'_{tc}=(1+\tanh a_c(g))Z_{tc}+b_c(g),\quad Z''_{tc}=(1+\gamma_c(m))Z'_{tc}+\beta_c(m)$$

$$q=\mathrm{MLP}_{32,96,128}(m),\qquad V_{tc}=(1+a_c(q))(XW_v)_{tc}+b_c(q)$$

$$A_s(q)=\mathrm{reshape}_{8\times32}(W_s q+b_s),\quad U_s=A_s(q)V_s,\quad s=1,\ldots,4$$

$$z=\bigl(1+\tanh w(g)\bigr)\,\mathrm{SiLU}\!\left(\mathrm{BN}\!\left[D(\mathrm{vec}\,X)+C(\mathrm{vec}\,U)\right]\right)$$

$$\pi_j=\frac{\exp(\ell_j)}{\sum_{s=1}^{7}\exp(\ell_s)},\quad p_k=\sum_{j=1}^{7}\pi_j p_{jk}$$

$$\mathbf p_j=(1-u_1,\ u_1(1-u_2),\ u_1u_2(1-u_3),\ u_1u_2u_3)$$

$$\mathcal L=-\frac{1}{2|B|}\sum_{i\in B}\log P_i(y_i)-\frac{1}{2|B_d|}\sum_{i\in B_d}\log p_i(h_i)$$

$$\Delta_{\mathrm{CE}}=L_{\mathrm{val}}-L_{\mathrm{train}},\qquad \Delta_{\mathrm{acc}}=100(A_{\mathrm{train}}-A_{\mathrm{val}})$$

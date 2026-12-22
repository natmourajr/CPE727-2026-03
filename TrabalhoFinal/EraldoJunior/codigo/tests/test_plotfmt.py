from tfdl.plotfmt import install, mt


def test_mt_troca_simbolos():
    assert mt("P_F: jatos aceitos (%)") == r"$P_{\mathrm{F}}$: jatos aceitos (%)"
    assert mt("R_η") == r"$R_\eta$"
    assert mt("Corte em E_ratio") == r"Corte em $E_{\mathrm{ratio}}$"
    assert mt("D_KL residual") == r"$D_{\mathrm{KL}}$ residual"
    assert mt("P_D(1−P_F)") == r"$P_{\mathrm{D}}$(1−$P_{\mathrm{F}}$)"


def test_mt_preserva_texto_sem_simbolo_e_mathtext():
    assert mt("sem corte") == "sem corte"
    assert mt(r"$R_{\mathrm{had}}$") == r"$R_{\mathrm{had}}$"
    assert mt("fig_gi_t") == "fig_gi_t"
    assert mt(3) == 3


def test_install_aplica_no_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    install()
    install()
    fig, ax = plt.subplots()
    ax.set_xlabel("R_had")
    assert ax.xaxis.label.get_text() == r"$R_{\mathrm{had}}$"
    plt.close(fig)

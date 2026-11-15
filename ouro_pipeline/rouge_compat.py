"""Preserve rouge==1.0.1 scores without recursive LCS reconstruction."""


def iterative_recon_lcs(x, y, exclusive=True):
    # Keep imports inside the function so its source can also patch the pinned
    # ROUGE dependency used by existing frozen evaluation snapshots.
    from rouge.rouge_score import Ngrams, _lcs

    i, j = len(x), len(y)
    table = _lcs(x, y)
    reconstructed = []
    while i and j:
        if x[i - 1] == y[j - 1]:
            reconstructed.append(x[i - 1])
            i -= 1
            j -= 1
        elif table[i - 1, j] > table[i, j - 1]:
            i -= 1
        else:
            # Match the original implementation's tie-breaking exactly.
            j -= 1
    reconstructed.reverse()
    return Ngrams(reconstructed, exclusive=exclusive)


def install_iterative_lcs():
    from rouge import rouge_score

    rouge_score._recon_lcs = iterative_recon_lcs

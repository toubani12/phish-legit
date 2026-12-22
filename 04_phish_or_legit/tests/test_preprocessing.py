from src.preprocessing.sequences import Vocab, encode_batch
from src.preprocessing.text import clean_text, mask_pii, normalize, tokenize


def test_clean_text_removes_source_artefacts():
    assert clean_text("\tURGENT  call\nnow ") == "URGENT call now"           # leading TAB (OCR artefact)
    assert clean_text("I'll be there in &lt;#&gt; mins &amp; ok") == "I'll be there in <num> mins & ok"
    assert clean_text("“quoted” – text…") == '"quoted" - text...'
    assert clean_text("ｆｕｌｌｗｉｄｔｈ") == "fullwidth"                    # NFKC
    assert clean_text(None) == "" and clean_text(float("nan")) == ""


def test_normalize_special_tokens():
    s = normalize("Call 0906 170 2894 or visit www.claim-now.tk, mail a.b@x.com. Win £900 at 7pm")
    assert "<phone>" in s and "<url>" in s and "<email>" in s and "£ <num>" in s
    assert s == s.lower() or "<" in s


def test_negations_and_obfuscation_preserved():
    toks = tokenize(normalize("We will NEVER ask for your PIN, don't share it. Your acc0unt at paypa1"))
    for w in ("never", "don't", "acc0unt", "paypa1", ","):
        assert w in toks
    assert "not" in tokenize(normalize("This is not urgent"))


def test_mask_pii_protects_url_digits():
    s = mask_pii("Go to bit.ly/12345678 or call +44 7700 900123 / pwd: hunter2")
    assert "bit.ly/12345678" in s and "<phone>" in s and "hunter2" not in s


def test_normalize_is_deterministic_and_idempotent_on_tokens():
    t = "Your parcel is held. Pay 1.99 GBP at parcel-help.info now!"
    assert normalize(t) == normalize(t)
    assert tokenize(normalize(normalize(t))) == tokenize(normalize(t))


def test_vocab_and_encoding():
    v = Vocab.build(["win a prize now", "win cash now", "see you later"], min_freq=2)
    assert v.itos[:2] == ["<pad>", "<oov>"] and "win" in v.stoi and "prize" not in v.stoi
    ids, lengths, trunc = encode_batch(["win prize now now now", ""], v, max_len=3)
    assert ids.shape == (2, 3) and list(lengths) == [3, 1] and list(trunc) == [True, False]
    assert ids[0, 1] == 1                     # 'prize' -> <oov>
    assert ids[1, 0] == 1 and ids[1, 1:].tolist() == [0, 0]   # empty message -> single <oov>, then padding

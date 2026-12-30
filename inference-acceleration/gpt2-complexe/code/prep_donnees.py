"""Corpus de remplacement (Hugging Face inaccessible depuis le conteneur) :
échantillon Europarl français de NLTK. Validation = une séance entière tenue à part (ep-00-02-16)."""
import zipfile, sys, os, numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
zp, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
z = zipfile.ZipFile(zp)
fr = sorted([i.filename for i in z.infolist() if '/french/' in i.filename and not i.is_dir()])
val_f = [f for f in fr if f.endswith('ep-00-02-16.fr')]
tr_f = [f for f in fr if f not in val_f]
txt = lambda fs: [l.strip() for f in fs for l in z.read(f).decode('utf-8', 'replace').splitlines() if l.strip()]
tr, va = txt(tr_f), txt(val_f)
EOT = "<|endoftext|>"
tok = Tokenizer(models.BPE()); tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(tr, trainers.BpeTrainer(vocab_size=8192, special_tokens=[EOT], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok.save(f"{out}/tokenizer.json")
eot = tok.token_to_id(EOT)
for name, lines in (("train", tr), ("validation", va)):
    ids = []
    for e in tok.encode_batch(lines): ids += e.ids + [eot]   # une ligne = une intervention
    np.array(ids, dtype=np.uint16).tofile(f"{out}/{name}.bin")
    print(name, len(lines), "lignes", len(ids), "tokens")

import json,os,sys,tempfile,unittest,subprocess,hashlib,random
from pathlib import Path
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from ifa_checkpoint import recover,save_epoch,dataset_fingerprint
from ifa_hf_import import import_rows,key
from ifa_instruction_train import ImagePrefix,encode_pair,split
from studio_voice_baseline import Voice,synthesize
from ifa_registry import manifest_id

class FoundationTests(unittest.TestCase):
    def test_epoch_recovery_and_mutation_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);torch.manual_seed(42)
            m=nn.Linear(2,1);opt=torch.optim.AdamW(m.parameters())
            x=torch.ones(1,2);loss=m(x).square().mean();loss.backward();opt.step()
            sig={"kind":"test","dataset":"A"}
            save_epoch(out,m,opt,sig,1,.5,[{"epoch":1}],{},True)
            want=m(x).detach().clone();m2=nn.Linear(2,1);opt2=torch.optim.AdamW(m2.parameters())
            start,best,h=recover(out,m2,opt2,sig)
            self.assertEqual((start,best,len(h)),(2,.5,1))
            self.assertTrue(torch.equal(want,m2(x).detach()))
            self.assertTrue(opt2.state)
            with self.assertRaises(ValueError):recover(out,m2,opt2,{"kind":"test","dataset":"B"})
    def test_dataset_fingerprint_checks_media_contents(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a";p.write_bytes(b"a");rows=[{"audio":"a"}]
            a=dataset_fingerprint(d,rows,"audio");p.write_bytes(b"b")
            self.assertNotEqual(a,dataset_fingerprint(d,rows,"audio"))
            with self.assertRaises(ValueError):dataset_fingerprint(d,[{"audio":"../other"}],"audio")
    def test_text_import_deduplicates_and_rejects_short(self):
        with tempfile.TemporaryDirectory() as d:
            cfg={"dataset":"demo/text","revision":"a"*40,"rights_confirmed":True,"license_note":"Synthetic test fixture only","kind":"text","language":"rw","columns":{"text":"content"}}
            value="Iyi ni interuro y'igerageza. "*5
            result=import_rows(cfg,[{"content":value},{"content":value.upper()},{"content":"short"}],Path(d)/"snapshot")
            self.assertEqual((result["accepted"],result["duplicates"],result["rejected"]),(1,1,1))
    def test_instruction_split_groups_duplicates_and_masks_prompt(self):
        class Tok:
            def encode(self,s):return type("Ids",(),{"ids":list(range(len(s)))})
        ids,labels=encode_pair(Tok(),"q","a",20,99)
        self.assertEqual(len(ids),len(labels));self.assertEqual(labels[-2:],[0,99])
        self.assertTrue(all(x==-100 for x in labels[:-2]))
        rows=[{"question":str(i),"answer":"a"} for i in range(20)]*2
        tr,va=split(rows);self.assertFalse({r["question"] for r in tr}&{r["question"] for r in va})
    def test_image_prefix_and_voice_v2_gradient(self):
        m=ImagePrefix(32);x=m(torch.rand(2,3,96,96));self.assertEqual(tuple(x.shape),(2,4,32));x.square().mean().backward()
        self.assertTrue(any(p.grad is not None for p in m.parameters()))
        v=Voice(10,"v2");spec,d=v(torch.tensor([[1,2,3]]),torch.tensor([0]),30,True)
        self.assertEqual(tuple(spec.shape),(30,201));(spec.mean()+d.square()).backward()
        self.assertTrue(all(p.grad is not None for p in v.parameters()))
        sr,wav=synthesize(None,"abc","gasaro",loaded=(v.eval(),{"a":1,"b":2,"c":3}))
        self.assertEqual(sr,16000);self.assertGreater(len(wav),0)
    def test_manifest_digest_is_order_independent(self):
        self.assertEqual(manifest_id({"b":1,"a":2}),manifest_id({"a":2,"b":1}))

class ActualTrainingTests(unittest.TestCase):
    def test_image_training_resume(self):
        from PIL import Image
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows=[]
            for cls in range(2):
                for i in range(5):
                    p=f"{cls}-{i}.png";rng=np.random.default_rng(10*cls+i);x=rng.integers(0,30,(96,96,3),dtype=np.uint8);x[:,:,cls]+=150
                    Image.fromarray(x).save(root/p);rows.append({"image":p,"label":str(cls),"consent":True})
            (root/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            script=Path(__file__).resolve().parents[1]/"scripts/studio_vision_train.py"
            env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
            for epochs in (1,2):
                subprocess.run([sys.executable,str(script),"--root",d,"--out",str(root/"run"),"--epochs",str(epochs)],check=True,env=env)
            state=torch.load(root/"run/last.pt",weights_only=True,map_location="cpu")
            self.assertEqual(state["epoch"],2);self.assertEqual(len(state["history"]),2)
            self.assertTrue((root/"run/best.pt").exists())
if __name__=="__main__":unittest.main()

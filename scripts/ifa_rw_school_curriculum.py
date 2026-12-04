"""Small native Kinyarwanda school curriculum, with concept-held-out validation
and separate paraphrase evaluation. No external model, no synthetic scores."""
import argparse, json, random, re, unicodedata, hashlib
from pathlib import Path
from collections import defaultdict, Counter
import torch
from ifa_instruction_train import train, split, load_text, model_digest
# Each concept has two training phrasings, one independent evaluation phrasing,
# and a short canonical answer. Original authored educational examples.
FACTS=[
("grammar","izina","Izina ni iki?","Izina risobanura iki mu kibonezamvugo?","Ijambo ryita umuntu, ikintu cyangwa ahantu ryitwa iki?","Ijambo ryita umuntu, ikintu, inyamaswa cyangwa ahantu."),
("grammar","inshinga","Inshinga ni iki?","Inshinga igaragaza iki?","Sobanura inshinga mu nteruro.","Ijambo rigaragaza igikorwa cyangwa imimerere."),
("grammar","ikinyazina","Ikinyazina ni iki?","Ikinyazina gikoreshwa gute?","Sobanura akamaro k'ikinyazina.","Ijambo rishobora gusimbura izina cyangwa kujyana na ryo."),
("grammar","interuro","Interuro ni iki?","Interuro isobanura iki?","Ni iki kigizwe n'amagambo atanga igitekerezo cyuzuye?","Amagambo atanga igitekerezo cyuzuye."),
("grammar","ubumwe","Ubwinshi bw'ijambo umwana ni ubuhe?","Umwana iyo ari benshi bitwa iki?","Hindura umwana mu bwinshi.","Abana."),
("grammar","igiti","Ubwinshi bw'ijambo igiti ni ubuhe?","Igiti mu bwinshi ni iki?","Andika igiti mu bwinshi.","Ibiti."),
("grammar","igitabo","Ubwinshi bw'ijambo igitabo ni ubuhe?","Igitabo mu bwinshi ni iki?","Hindura igitabo mu bwinshi.","Ibitabo."),
("grammar","umuntu","Ubwinshi bw'ijambo umuntu ni ubuhe?","Umuntu mu bwinshi ni iki?","Andika umuntu mu bwinshi.","Abantu."),
("grammar","ishuri","Ubwinshi bw'ijambo ishuri ni ubuhe?","Ishuri mu bwinshi ni iki?","Hindura ishuri mu bwinshi.","Amashuri."),
("grammar","intebe","Ubwinshi bw'ijambo intebe ni ubuhe?","Intebe nyinshi zitwa iki?","Andika intebe mu bwinshi.","Intebe."),
("grammar","injangwe","Ubwinshi bw'ijambo injangwe ni ubuhe?","Injangwe nyinshi zitwa iki?","Hindura injangwe mu bwinshi.","Injangwe."),
("grammar","subject","Ni irihe jambo rigaragaza ukora igikorwa mu nteruro 'Umwana arasoma'?","Muri 'Umwana arasoma', ni nde usoma?","Garagaza ukora igikorwa: Umwana arasoma.","Umwana."),
("grammar","verb","Ni iyihe nshinga mu nteruro 'Umwana arasoma'?","Muri 'Umwana arasoma', ijambo rigaragaza igikorwa ni irihe?","Garagaza inshinga: Umwana arasoma.","Arasoma."),
("grammar","past","Ijambo 'ejo hashize' rigaragaza igihe ki?","Ejo hashize ni igihe cyashize cyangwa kizaza?","Vuga igihe kigaragazwa na ejo hashize.","Igihe cyashize."),
("grammar","future","Ijambo 'ejo hazaza' rigaragaza igihe ki?","Ejo hazaza ni igihe cyashize cyangwa kizaza?","Vuga igihe kigaragazwa na ejo hazaza.","Igihe kizaza."),
("grammar","questionmark","Akabazo gakoreshwa ryari?","Ikimenyetso ? gisoza interuro bwoko ki?","Ni ryari dukoresha akabazo?","Iyo tubaza ikibazo."),
("grammar","period","Akadomo gakoreshwa ryari?","Ikimenyetso . gisoza iki?","Akadomo gasoza iki?","Interuro yemeza cyangwa ihakana."),
("grammar","negation","Hakana interuro 'Ndiga'.","Andika Ndiga mu buryo bwo guhakana.","Ndiga ihinduka ite iyo uhakana?","Sinig​a.".replace("\u200b","")),
("biology","heart","Umutima ukora iki?","Akamaro k'umutima mu mubiri ni akahe?","Ni uruhe ruhare rw'umutima?","Usunika amaraso mu mubiri."),
("biology","lungs","Ibihaha bikora iki?","Ibihaha bifasha umubiri gute?","Vuga akamaro k'ibihaha.","Bifasha umubiri guhumeka no guhererekanya imyuka."),
("biology","brain","Ubwonko bukora iki?","Akamaro k'ubwonko ni akahe?","Ubwonko bufasha umubiri gute?","Bugenzura ibikorwa byinshi by'umubiri."),
("biology","roots","Imizi y'igihingwa ikora iki?","Akamaro k'imizi ni akahe?","Imizi ifasha igihingwa gute?","Inyunyuza amazi n'imyunyu ngugu mu butaka."),
("biology","photosynthesis","Ibimera bikoresha urumuri rw'izuba gukora iki?","Urumuri rw'izuba rufasha ibimera iki?","Ni iki ibimera bikora bikoresheje urumuri rw'izuba?","Gukora ibiribwa byabyo."),
("biology","oxygen","Ni uwuhe mwuka umubiri ukoresha mu guhumeka kugira ngo ubone ingufu?","Umubiri ukenera uwuhe mwuka mu guhumeka?","Vuga umwuka ukenewe mu guhumeka kw'uturemangingo.","Ogusijeni."),
("biology","skeleton","Amagufwa afasha umubiri iki?","Akamaro k'amagufwa ni akahe?","Ni iki amagufwa akorera umubiri?","Atuma umubiri ugira ishusho kandi akarinda zimwe mu ngingo."),
("biology","teeth","Amenyo akora iki?","Akamaro k'amenyo ni akahe?","Amenyo afasha iki mu gihe cyo kurya?","Aca kandi agasya ibiribwa."),
("biology","seed","Imbuto ikenera iki kugira ngo imere?","Ni ibihe bintu by'ingenzi bituma imbuto imera?","Imbuto imera iyo ibonye iki?","Amazi, ogusijeni n'ubushyuhe bukwiye."),
("biology","skin","Uruhu rufasha umubiri iki?","Akamaro k'uruhu ni akahe?","Uruhu rukora iki ku mubiri?","Rurinda umubiri kandi rugafasha kugenzura ubushyuhe."),
("physics","light","Izuba ritanga iki?","Ni iki tubona ku zuba ku bijyanye n'ingufu?","Izuba riduha iki?","Urumuri n'ubushyuhe."),
("physics","gravity","Kuki ikintu urekuye kigwa hasi?","Ni izihe mbaraga zituma ibintu bigwa ku Isi?","Ni iki gikurura ibintu ku Isi?","Imbaraga rukuruzi."),
("physics","sound","Ijwi rituruka ku ki?","Ni iki gitera ijwi?","Ijwi rikorwa n'iki?","Kunyeganyega kw'ibintu."),
("physics","magnet","Rukuruzi ikurura iki?","Ni ubuhe bwoko bw'icyuma rukuruzi ishobora gukurura?","Tanga urugero rw'icyuma gikururwa na rukuruzi.","Icyuma kirimo feri."),
("physics","temperature","Ni iki gipima ubushyuhe?","Igikoresho cyo gupima ubushyuhe cyitwa iki?","Vuga igikoresho gipima ubushyuhe.","Terimometero."),
("physics","friction","Imbaraga z'ubwikanyize zikora iki?","Ubwikanyize bugira ingaruka ki ku kintu kigenda?","Ni iki ubwikanyize bukora ku kintu kinyerera?","Burwanya ukunyeganyega kw'ibintu bikoranaho."),
("physics","energy","Ni iki gituma amatara y'amashanyarazi yaka?","Itara ry'amashanyarazi rikoresha izihe ngufu?","Itara rihabwa iki kugira ngo ryake?","Ingufu z'amashanyarazi."),
("chemistry","water","Amazi agizwe n'ibihe binyabutabire?","Ni ibihe binyabutabire bigize amazi?","H2O igizwe n'iki?","Hidirojeni na ogusijeni."),
("chemistry","ice","Urubura ni amazi ameze ate?","Amazi akomeye yitwa iki?","Urubura ni iyihe mimerere y'amazi?","Amazi akomeye."),
("chemistry","melting","Urubura ruhinduka amazi iyo bigenze bite?","Ni iki gitera urubura gushonga?","Urubura rushonga iyo rubonye iki?","Iyo rubonye ubushyuhe buhagije."),
("chemistry","evaporation","Amazi ahinduka umwuka binyuze mu ki?","Ni iyihe nzira amazi anyuramo ahinduka umwuka ku buso bwayo?","Amazi aba umwuka ku buso bwayo binyuze mu ki?","Guhinduka umwuka."),
("chemistry","air","Umwuka duhumeka ugizwe ahanini n'iki?","Ni uwuhe mwuka wiganje mu kirere?","Ikirere kigizwe ahanini n'uwuhe mwuka?","Nitorojeni."),
("chemistry","mixture","Amazi arimo umunyu ni uruvange?","Iyo umunyu ushonga mu mazi, tubona iki?","Amazi avanze n'umunyu akora iki?","Uruvange rw'amazi n'umunyu."),
("earth","daynight","Kuki habaho amanywa n'ijoro?","Ni iki gitera amanywa n'ijoro?","Amanywa n'ijoro biterwa n'iki?","Kwizenguruka kw'Isi."),
("earth","orbit","Isi izenguruka iki?","Ni iki Isi izenguruka mu mwaka?","Isi igenda izenguruka uwuhe mubumbe cyangwa inyenyeri?","Izuba."),
("earth","moon","Ukwezi ni iki ku Isi?","Ukwezi kuzenguruka iki?","Ukwezi ni icyogajuru karemano cy'iki?","Isi."),
("earth","rain","Imvura iva he?","Imvura ituruka he?","Ni hehe ibitonyanga by'imvura biva?","Mu bicu."),
("earth","soil","Ubutaka bufasha ibimera iki?","Akamaro k'ubutaka ku bimera ni akahe?","Ubutaka buha ibimera iki?","Amazi, imyunyu ngugu n'aho imizi ifata."),
("earth","recycle","Kongera gukoresha ibikoresho bifasha iki?","Kuki tugomba kugabanya no kongera gukoresha imyanda?","Kongera gukoresha ibikoresho bifitiye ibidukikije akahe kamaro?","Bigabanya imyanda n'ikoreshwa ry'umutungo kamere."),
("earth","solar","Ingufu z'izuba ni ingufu zishobora kongera kuboneka?","Ese izuba ni isoko ry'ingufu zivugururwa?","Ingufu zikomoka ku zuba zibarirwa mu zihe ngufu?","Ingufu zivugururwa."),
("general","capital","Umurwa mukuru w'u Rwanda ni uwuhe?","U Rwanda rufite uwuhe murwa mukuru?","Vuga umurwa mukuru w'u Rwanda.","Kigali."),
("general","continent","U Rwanda ruherereye ku wuhe mugabane?","U Rwanda ruri ku mugabane uwuhe?","Vuga umugabane u Rwanda ruherereyemo.","Afurika."),
("general","week","Icyumweru kigira iminsi ingahe?","Iminsi y'icyumweru ni ingahe?","Umubare w'iminsi mu cyumweru ni uwuhe?","7."),
("general","year","Umwaka usanzwe ugira amezi angahe?","Amezi y'umwaka ni angahe?","Vuga umubare w'amezi mu mwaka.","12."),
("general","clock","Isaha imwe igira iminota ingahe?","Iminota ingahe igize isaha imwe?","Umubare w'iminota mu isaha imwe ni uwuhe?","60."),
("general","reading","Gusoma bidufasha iki?","Kuki gusoma ari ingirakamaro?","Akamaro ko gusoma ni akahe?","Bidufasha kubona ubumenyi no kumva amakuru."),
]
def rows():
    trainrows=[];test=[]
    for topic,g,q1,q2,q3,a in FACTS:
        for q in (q1,q2):
            trainrows.append(dict(question=q,answer=a,language="rw",consent=True,group=g,topic=topic))
        test.append(dict(question=q3,answer=a,language="rw",consent=True,group=g,topic=topic))
    return trainrows,test
def norm(s):
    return " ".join(unicodedata.normalize("NFC",s).casefold().strip().rstrip(".!?").split())
def evaluate(path,probes,trained_groups):
    tok,m=load_text(path,"cuda" if torch.cuda.is_available() else "cpu")
    m.eval();device=next(m.parameters()).device;results=[]
    with torch.inference_mode():
        for r in probes:
            ids=tok.encode("User: "+r["question"]+"\nAssistant: ").ids
            limit=min(80,m.config.n_positions//2);ids=ids[-(m.config.n_positions-limit):]
            out=m.generate(torch.tensor([ids],device=device),max_new_tokens=limit,do_sample=False,pad_token_id=m.config.eos_token_id)
            answer=tok.decode(out[0,len(ids):].tolist(),skip_special_tokens=True)
            results.append({**r,"completion":answer,"exact":norm(answer)==norm(r["answer"]),"partition":"seen_concept_new_wording" if r["group"] in trained_groups else "unseen_concept"})
    stats={}
    for field in ("topic","partition"):
        for name in sorted({r[field] for r in results}):
            subset=[r for r in results if r[field]==name];stats[field+":"+name]={"correct":sum(r["exact"] for r in subset),"total":len(subset)}
    return {"model_digest":model_digest(path),"parameters":sum(p.numel() for p in m.parameters()),"exact":sum(r["exact"] for r in results),"total":len(results),"breakdown":stats,"distinct_completions":len({norm(r["completion"]) for r in results}),"most_common":Counter(norm(r["completion"]) for r in results).most_common(5),"results":results}
def main():
    p=argparse.ArgumentParser();p.add_argument("--model",required=True);p.add_argument("--out",required=True);p.add_argument("--epochs",type=int,default=3);p.add_argument("--prepare-only",action="store_true");a=p.parse_args()
    if not 1<=a.epochs<=20:p.error("epochs must be 1–20")
    out=Path(a.out).resolve();source=Path(a.model).resolve()
    if out.exists() or out==source or source in out.parents or out in source.parents:raise ValueError("Choose new output outside original model")
    if not a.prepare_only and not (source/"config.json").is_file():raise ValueError("Select existing HF checkpoint directory")
    out.mkdir(parents=True);root=out/"curriculum";root.mkdir()
    training,test=rows();tr,va=split(training);groups={r["group"] for r in tr}
    assert not groups.intersection(r["group"] for r in va)
    assert not {norm(r["question"]) for r in training}.intersection(norm(r["question"]) for r in test)
    (root/"manifest.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in training),encoding="utf-8")
    (root/"test.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in test),encoding="utf-8")
    info={"source":"original authored pilot; Kinyarwanda educational review recommended","train":len(tr),"validation":len(va),"test":len(test),"train_groups":sorted(groups),"validation_groups":sorted({r["group"] for r in va}),"approval":False}
    (root/"manifest.json").write_text(json.dumps(info,ensure_ascii=False,indent=2));print(json.dumps(info),flush=True)
    if a.prepare_only:return
    before=evaluate(source,test,groups)
    (out/"before.json").write_text(json.dumps(before,ensure_ascii=False,indent=2))
    train(source,root,out/"candidate",a.epochs,lr=5e-5)
    after=evaluate(out/"candidate"/"final",test,groups)
    report={"status":"trained_not_approved","before":before,"after":after,"curriculum":info,"limitation":"Exact canonical answer match is narrow; unseen concepts are exploratory; human review needed."}
    (out/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({"before":before["exact"],"after":after["exact"],"total":after["total"],"approval":False}),flush=True)
if __name__=="__main__":main()

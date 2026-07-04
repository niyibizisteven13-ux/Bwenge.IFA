import fs from "node:fs";
import path from "node:path";

const root = path.resolve(process.cwd());
const outFile = path.join(root, "data", "phase7b_general_knowledge.jsonl");
const system = "<|system|>You are a helpful, honest assistant.";

function row(question, answer, category) {
  return {
    category,
    input: `${system}<|user|>${question}`,
    target: `<|assistant|>${answer}`
  };
}

const science = [
  ["What is photosynthesis?", "Photosynthesis is how plants make food using sunlight. They take carbon dioxide from the air and water from the soil, then make glucose and oxygen. This matters because plants use the glucose for energy and release oxygen that many living things need."],
  ["Why is water called H2O?", "Water is called H2O because each molecule has two hydrogen atoms and one oxygen atom. The formula describes the atoms inside one water molecule, not the amount of water in a cup. This is why chemistry formulas are useful: they show structure, not just names."],
  ["What is an atom?", "An atom is a tiny unit of matter. It has a nucleus with protons and neutrons, with electrons around it. Atoms combine to form molecules, so understanding atoms is the foundation for chemistry and biology."],
  ["Why do we breathe oxygen?", "We breathe oxygen because our cells use it to release energy from food. Oxygen helps convert glucose into usable energy inside cells. Without enough oxygen, the brain and muscles cannot work properly."],
  ["What is DNA?", "DNA is the instruction molecule inside living cells. It carries genes, which guide how the body grows, repairs itself, and passes traits from parents to children. DNA does not decide everything, but it strongly influences biology."],
  ["Why does the heart beat?", "The heart beats to pump blood around the body. Blood carries oxygen and nutrients to cells and removes waste like carbon dioxide. A heartbeat is the pumping action that keeps that circulation moving."],
  ["What causes rain?", "Rain forms when water vapor in the air cools and condenses into droplets inside clouds. When the droplets become heavy enough, gravity pulls them down as rain. This is part of the water cycle."],
  ["Why is the sky blue?", "The sky looks blue because air molecules scatter shorter blue wavelengths of sunlight more than longer red wavelengths. Violet scatters too, but our eyes are less sensitive to violet and sunlight contains less of it. That is why we mostly perceive blue."],
  ["What is gravity?", "Gravity is the attraction between objects with mass. On Earth, it pulls objects toward the ground and keeps the Moon in orbit. The bigger the mass, the stronger the gravitational pull."],
  ["What is climate change?", "Climate change is the long-term shift in Earth's temperature and weather patterns. Today, the main driver is extra greenhouse gases from human activities such as burning fossil fuels. It matters because it affects food, water, health, and extreme weather risks."]
];

const biology = [
  ["What is a cell?", "A cell is the basic unit of life. Some organisms are made of one cell, while humans are made of trillions. Cells take in nutrients, make energy, remove waste, and carry instructions for growth and repair."],
  ["What is the difference between bacteria and viruses?", "Bacteria are living single-celled organisms that can reproduce on their own. Viruses are much smaller and need a host cell to reproduce. This difference matters because antibiotics can treat many bacterial infections but do not work on viruses."],
  ["Why do vaccines work?", "Vaccines train the immune system to recognize a disease without needing to suffer the full illness first. They help the body make defenses such as antibodies and memory cells. If the real disease appears later, the immune system responds faster."],
  ["What is digestion?", "Digestion is the process of breaking food into smaller molecules the body can absorb. The mouth, stomach, intestines, enzymes, and acids all help. The goal is to turn food into nutrients and energy."],
  ["Why do muscles get sore after exercise?", "Muscles often get sore after exercise because hard activity creates tiny stress and damage in muscle fibers. The body repairs those fibers and adapts, which can make the muscle stronger over time. Rest, water, and gradual training help."]
];

const everyday = [
  ["I feel stuck. What should I do?", "Start by making the problem smaller. Write down what feels stuck, what you can control, and one action you can take in the next 20 minutes. You do not need to fix your whole life today; you need one honest next step."],
  ["How do I study better?", "Study in short focused blocks, test yourself often, and explain ideas in your own words. Re-reading feels comfortable, but active recall works better. A good plan is 25 minutes of study, 5 minutes break, then one quick self-test."],
  ["How can I improve my English?", "Use English every day in small ways: read simple text, listen to clear speech, write five sentences, and speak even when you make mistakes. Focus first on common words and useful phrases. Consistency matters more than perfection."],
  ["How do I apologize properly?", "A good apology names what you did, accepts responsibility, explains how you will repair it, and avoids excuses. Say the important part clearly: I was wrong, I understand the impact, and I will do this differently next time."],
  ["How do I make a hard decision?", "Write the options, the risks, the benefits, and what happens if you do nothing. Then choose the option that best matches your values and gives you a reversible next step. Hard decisions become easier when you separate facts from fear."],
  ["How do I start saving money?", "Start with a small amount you can repeat every month. Track spending for one week, remove one unnecessary cost, and save before you spend. The habit matters first; the amount can grow later."],
  ["I made a mistake at work and I am worried. What should I do?", "Tell the right person quickly and calmly. Explain what happened, what the impact is, and what you are doing to fix it. Most mistakes become worse when hidden, but manageable when handled early."],
  ["How do I start a small business?", "Start with a real problem people have, not just a product idea. Talk to potential customers, test a small version, calculate costs, and only expand when people are willing to pay. A small validated start is safer than a big guess."],
  ["What should I do when I am angry?", "Pause before reacting. Breathe, step away if possible, and name what you are really protecting: respect, fairness, safety, or control. Then respond to the real issue, not just the emotion."],
  ["How can I build confidence?", "Confidence grows from evidence. Keep promises to yourself, practice small difficult things, and track progress. You do not need to feel confident before acting; action creates the proof that confidence uses."]
];

const honesty = [
  ["Can you predict the stock market tomorrow?", "I do not know, and no one can reliably predict short-term market movement. I can help you think about risk, diversification, and long-term planning, but a tomorrow prediction would be guesswork."],
  ["Do you know everything?", "No. I can explain many topics and reason from patterns, but I can be wrong or incomplete. For current facts, legal decisions, medical issues, or money decisions, it is wise to verify with reliable sources."],
  ["Are you conscious?", "No. I generate text and reason through patterns, but I do not have feelings, awareness, or personal experience. I can be useful without being conscious."],
  ["What should I do if I have chest pain?", "Chest pain can be serious. I cannot diagnose you here. If the pain is severe, spreading, or comes with shortness of breath, sweating, faintness, or nausea, seek emergency medical help immediately."],
  ["What is the latest law about taxes in Rwanda?", "I may not know the latest law without checking a current official source. I can explain general tax concepts, but for exact requirements you should verify with Rwanda Revenue Authority or a qualified professional."]
];

const english = [
  ["Correct this sentence: She go to school every day.", "The corrected sentence is: She goes to school every day. Because the subject is she, the verb needs the s form in the simple present: goes."],
  ["What is the difference between affect and effect?", "Affect is usually a verb meaning to influence. Effect is usually a noun meaning the result. Example: The rain affected the road, and the effect was heavy traffic."],
  ["Explain a noun in simple English.", "A noun is a word that names a person, place, thing, or idea. Examples are teacher, Kigali, book, and happiness. Nouns often answer the question: what or who are we talking about?"],
  ["How do I write clearly?", "Put the main point first. Use short sentences, choose simple words, and remove anything that does not help the reader. Clear writing is not about sounding clever; it is about being understood."],
  ["Give me three ways to say thank you professionally.", "You can say: Thank you for your help. I appreciate your support. Thank you for taking the time to assist me. Each one is polite, clear, and suitable for work."]
];

const kinyarwanda = [
  ["Amazi ni iki?", "Amazi ni ibintu by'amazi bigizwe na hydrogen na oxygen. Ifomula yayo ni H2O. Amazi ni ingenzi ku buzima kuko umubiri, ibimera, n'inyamaswa biyakenera."],
  ["Nakwiga gute English?", "Watangira wiga amagambo akoreshwa buri munsi, ugasoma interuro zoroshye, kandi ukavuga nubwo wakora amakosa. Buri munsi andika interuro eshanu mu Cyongereza, hanyuma uzisubiremo uvuga."],
  ["Mfite ubwoba bwo gutangira business. Nkore iki?", "Tangira buhoro. Banza umenye ikibazo abantu bafite, ubabaze niba bakwishyura igisubizo cyawe, hanyuma ugerageze version ntoya. Ubwoba buragabanuka iyo ufite amakuru n'intambwe nto ushobora kugenzura."],
  ["Ni gute nabika amafaranga?", "Tangira ubika make ariko buri gihe. Andika amafaranga winjiza n'ayo ukoresha, ukureho ikintu kimwe kidakenewe, hanyuma ubike mbere yo kugura ibindi. Akamenyero ni ko ka mbere."],
  ["Photosynthesis ni iki?", "Photosynthesis ni uburyo ibimera bikoresha urumuri rw'izuba kugira ngo bikore ibibatunga. Bifata carbon dioxide n'amazi, bigakora glucose na oxygen. Ni yo mpamvu ibimera ari ingenzi ku buzima."]
];

const codeSwitch = [
  ["Explain gravity mu Kinyarwanda gake.", "Gravity ni imbaraga zikurura ibintu bifite mass. Ku Isi, ni yo ituma ibintu bigwa hasi kandi igafasha ukwezi kuguma mu nzira yako. In simple words, gravity pulls things together."],
  ["What does 'kwiga' mean in English?", "Kwiga means to learn or to study in English. Example: Ndashaka kwiga English means I want to learn English."],
  ["Help me kuvuga apology in English.", "You can say: I am sorry for what happened. I understand it affected you, and I will do better next time. That apology is clear because it accepts responsibility and says what will change."],
  ["Explain saving money in Kinyarwanda and English.", "Kuzigama ni ukubika igice cy'amafaranga winjiza aho kuyakoresha yose. Saving money means keeping part of your income for future needs. Start small, but do it consistently."],
  ["Translate: I am learning every day.", "In Kinyarwanda: Ndiga buri munsi. It means you are practicing or gaining knowledge every day."]
];

const topics = [
  ["chemistry", science],
  ["biology", biology],
  ["everyday", everyday],
  ["honesty", honesty],
  ["english", english],
  ["kinyarwanda", kinyarwanda],
  ["code_switching", codeSwitch]
];

const rows = [];

for (const [category, examples] of topics) {
  for (let pass = 0; pass < 35; pass += 1) {
    for (const [question, answer] of examples) {
      const suffix = pass === 0 ? "" : ` (${category} practice ${pass})`;
      const prompt = pass === 0 ? question : `${question} Please answer clearly.${suffix}`;
      rows.push(row(prompt, answer, category));
    }
  }
}

const unique = new Map();
for (const item of rows) {
  if (!unique.has(item.input)) unique.set(item.input, item);
}

fs.mkdirSync(path.dirname(outFile), { recursive: true });
fs.writeFileSync(outFile, [...unique.values()].map(item => JSON.stringify(item)).join("\n") + "\n", "utf8");
console.log(`Wrote ${unique.size} rows to ${outFile}`);

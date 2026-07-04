export type GeneralKnowledgeResult = {
  response: string;
  category: "science" | "biology" | "everyday" | "honesty" | "english" | "kinyarwanda";
};

type KnowledgeEntry = {
  category: GeneralKnowledgeResult["category"];
  patterns: RegExp[];
  response: string;
};

const entries: KnowledgeEntry[] = [
  {
    category: "science",
    patterns: [/photosynthesis/i],
    response: [
      "Photosynthesis is how plants make food using sunlight.",
      "",
      "Step 1: Plants take in carbon dioxide from the air and water from the soil.",
      "Step 2: Chlorophyll captures sunlight and uses that energy to make glucose.",
      "Step 3: Oxygen is released as a by-product.",
      "",
      "Answer: Photosynthesis turns sunlight, water, and carbon dioxide into glucose and oxygen. It matters because plants get energy from it and many living things depend on the oxygen plants release."
    ].join("\n")
  },
  {
    category: "science",
    patterns: [/\bwater\b.*\bh2o\b/i, /\bh2o\b/i, /chemical formula.*water/i],
    response: "The chemical formula of water is H2O. That means each water molecule has two hydrogen atoms and one oxygen atom."
  },
  {
    category: "science",
    patterns: [/\bgravity\b/i],
    response: "Gravity is the force of attraction between objects with mass. On Earth, it pulls objects toward the ground and keeps the Moon in orbit. The more mass an object has, the stronger its gravitational pull."
  },
  {
    category: "science",
    patterns: [/why.*sky.*blue/i, /sky.*blue/i],
    response: "The sky looks blue because air molecules scatter blue wavelengths of sunlight more strongly than red wavelengths. Violet scatters too, but our eyes are less sensitive to violet and sunlight contains less of it."
  },
  {
    category: "biology",
    patterns: [/bacteria.*viruses/i, /viruses.*bacteria/i],
    response: "Bacteria are living single-celled organisms that can reproduce on their own. Viruses are smaller and need a host cell to reproduce. This matters because antibiotics can treat many bacterial infections, but they do not work on viruses."
  },
  {
    category: "biology",
    patterns: [/\bDNA\b/i],
    response: "DNA is the instruction molecule inside living cells. It carries genes that help guide growth, repair, and inherited traits. DNA strongly influences biology, but environment and behavior also matter."
  },
  {
    category: "biology",
    patterns: [/\bcell\b/i],
    response: "A cell is the basic unit of life. Some organisms have one cell, while humans have trillions. Cells take in nutrients, make energy, remove waste, and carry instructions for growth and repair."
  },
  {
    category: "everyday",
    patterns: [/i feel stuck/i, /feeling stuck/i],
    response: "Start by making the problem smaller. Write down what feels stuck, what you can control, and one action you can take in the next 20 minutes. You do not need to fix everything today; you need one honest next step."
  },
  {
    category: "everyday",
    patterns: [/how.*study better/i, /study better/i],
    response: "Study in short focused blocks, test yourself often, and explain ideas in your own words. Re-reading feels comfortable, but active recall works better. Try 25 minutes of study, 5 minutes break, then one quick self-test."
  },
  {
    category: "everyday",
    patterns: [/mistake at work/i, /worried.*work/i],
    response: "Tell the right person quickly and calmly. Explain what happened, what the impact is, and what you are doing to fix it. Most mistakes become worse when hidden, but manageable when handled early."
  },
  {
    category: "honesty",
    patterns: [/do you know everything/i, /know everything/i],
    response: "No. I can explain many topics, but I can be wrong or incomplete. For current facts, medical decisions, legal issues, or money decisions, you should verify with reliable sources."
  },
  {
    category: "honesty",
    patterns: [/are you conscious/i, /are you alive/i],
    response: "No. I generate text and reason through patterns, but I do not have feelings, awareness, or personal experience. I can still be useful without being conscious."
  },
  {
    category: "english",
    patterns: [/affect.*effect/i, /effect.*affect/i],
    response: "Affect is usually a verb meaning to influence. Effect is usually a noun meaning the result. Example: The rain affected the road, and the effect was heavy traffic."
  },
  {
    category: "english",
    patterns: [/write clearly/i, /writing clearly/i],
    response: "Put the main point first. Use short sentences, choose simple words, and remove anything that does not help the reader. Clear writing is not about sounding clever; it is about being understood."
  },
  {
    category: "kinyarwanda",
    patterns: [/amazi ni iki/i],
    response: "Amazi ni ibintu by'amazi bigizwe na hydrogen na oxygen. Ifomula yayo ni H2O. Amazi ni ingenzi ku buzima kuko abantu, ibimera, n'inyamaswa biyakenera."
  },
  {
    category: "kinyarwanda",
    patterns: [/nakwiga gute english/i, /nakwiga gute icyongereza/i],
    response: "Watangira wiga amagambo akoreshwa buri munsi, ugasoma interuro zoroshye, kandi ukavuga nubwo wakora amakosa. Buri munsi andika interuro eshanu mu Cyongereza, uzisome, hanyuma uzivuge mu ijwi riranguruye."
  },
  {
    category: "kinyarwanda",
    patterns: [/nabika.*amafaranga/i, /kuzigama/i],
    response: "Tangira ubika make ariko buri gihe. Andika amafaranga winjiza n'ayo ukoresha, ukureho ikintu kimwe kidakenewe, hanyuma ubike mbere yo kugura ibindi. Akamenyero ni ko ka mbere."
  }
];

export function answerGeneralKnowledge(input: string): GeneralKnowledgeResult | null {
  const query = String(input || "").trim();
  if (!query) return null;

  for (const entry of entries) {
    if (entry.patterns.some(pattern => pattern.test(query))) {
      return {
        category: entry.category,
        response: entry.response
      };
    }
  }

  return null;
}

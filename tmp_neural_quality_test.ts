import { assessNeuralResponse } from './src/utils/neuralQualityGate.ts';
const queries = [
  'What are the latest interest rate trends?',
  'Explain how inflation affects consumer savings.',
  'What sources support your answer?',
  'What should a new investor consider today?'
];
const responses = [
  'The Federal Reserve has taken action on this issue in recent weeks: it lowered rates for most income groups between 2% and 5%. This is because many people with fixed incomes now want to reduce their payments every month or so until they can make enough money today without aid from government assistance (see chart 1).',
  'The private sector is shrinking and the wealthy making less than they used to make in their lifetimes. This matters because most people today save for retirement or emergencies while on fixed income.',
  'I cannot know live facts without access to source information; I can help improve the message by summarizing what is known and providing examples of use cases that do not involve trusted data or software updates regularly',
  'I don\'t know every single reason for holding an old investment or risk tolerance strategy anymore: short-term costs increase the longer you hold it in existence; long term gains mean less change and stability than one might think!'
];
for (let i = 0; i < queries.length; i++) {
  const result = assessNeuralResponse(queries[i], responses[i]);
  console.log('QUERY', queries[i]);
  console.log('OK', result.ok);
  console.log('SCORE', result.score);
  console.log('ISSUES', result.issues);
  console.log('CLEANED', result.cleaned);
  console.log('---');
}

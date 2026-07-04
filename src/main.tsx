import {StrictMode} from 'react';
import {createRoot} from 'react-dom/client';
import App from './App.tsx';
import EsokoAI from './EsokoAI.tsx';
import './index.css';

const Root = window.location.pathname.startsWith('/esoko') ? EsokoAI : App;

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Root />
  </StrictMode>,
);

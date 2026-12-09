# Fruit Inventory — React dashboard

Pages: Counter (live stock, counter window, dispatch), Models & Metrics, Fine-tune, Evaluate.

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # production build in dist/
```

The backend must be running (`uvicorn backend:app` in the project root). Change `BASE_URL` in `src/api.js` if it
runs somewhere else.

import app from './src/server/app.ts';

const PORT = Number(process.env.PORT || 3000);

app.listen(PORT, '0.0.0.0', () => {
  console.log(`ToolLoop Research API listening on http://0.0.0.0:${PORT}`);
});

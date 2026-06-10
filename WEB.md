# Uruchomienie aplikacji webowej

## 1. Instalacja zależności Python

```powershell
pip install -r backend/requirements.txt
```

## 2. Instalacja zależności npm

```powershell
npm install
npm --prefix frontend install
```

## 3. Przygotowanie modelu kNN

Ten krok należy wykonać jednorazowo:

```powershell
npm run prepare:knn
```

## 4. Uruchomienie aplikacji

```powershell
npm run dev
```

Po uruchomieniu:

- frontend: `http://localhost:3000`
- backend: `http://localhost:5000`

# frontend (M2.13): build the React app with Node, serve the static files with nginx.
# build context is src/frontend/

# ---- 1. build ----
# The bundle is plain JS/CSS, the same on every CPU, so this stage runs on the build machine's own
# platform: a Mac builds the linux/amd64 image for Cloud Run without emulating Node.
FROM --platform=$BUILDPLATFORM node:24-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
# The browser calls the API directly, so its URL is baked into the bundle at build time.
ARG VITE_API_URL=http://localhost:9000
ENV VITE_API_URL=$VITE_API_URL
RUN npm run build

# ---- 2. serve ----
FROM nginx:alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
# Cloud Run sends traffic to this port (make deploy-web passes --port=3000).
EXPOSE 3000

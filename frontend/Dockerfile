# Build the SPA, then serve the static output from nginx. Two stages so the
# runtime image carries no node_modules and no toolchain.

FROM node:22-alpine AS build
WORKDIR /app

# VITE_ vars are inlined at build time, not read at runtime, so the API base URL
# has to be known here.
ARG VITE_API_BASE_URL=http://localhost:8000
ENV VITE_API_BASE_URL=$VITE_API_BASE_URL

COPY package.json package-lock.json* ./
RUN npm ci --no-fund --no-audit || npm install --no-fund --no-audit

COPY . .
RUN npm run build

FROM nginx:1.27-alpine AS runtime
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
# 127.0.0.1, not localhost: nginx binds IPv4 only, while `localhost` can resolve
# to ::1 first and make a healthy container report unhealthy.
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s \
  CMD wget -qO- http://127.0.0.1/ >/dev/null 2>&1 || exit 1
CMD ["nginx", "-g", "daemon off;"]

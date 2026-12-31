# The search demo as one image: the server, the model and a prebuilt index.
# Building takes a while, because it embeds all 100,000 sentences.

FROM rust:1-trixie AS build
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY crates crates
RUN cargo build --release --locked -p hopscotch-demo
COPY demo/sentences.tsv demo/
RUN target/release/hopscotch-demo build

FROM debian:trixie-slim
WORKDIR /app
COPY --from=build /app/target/release/hopscotch-demo ./
COPY --from=build /app/demo demo
COPY --from=build /app/data data
USER nobody
# Cloud Run sets PORT.
ENV PORT=8080
EXPOSE 8080
CMD ["./hopscotch-demo", "serve"]

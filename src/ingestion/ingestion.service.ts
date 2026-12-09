import { Chroma } from '@langchain/community/vectorstores/chroma';
import { Document } from '@langchain/core/documents';
import {
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
} from '@langchain/google-genai';
import { CharacterTextSplitter } from '@langchain/textsplitters';
import { Injectable, Logger } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { ChromaClient } from 'chromadb';
import * as fs from 'fs';
import * as path from 'path';

@Injectable()
export class IngestionService {
  private readonly logger = new Logger(IngestionService.name);
  private readonly collectionName = 'company_docs_gemini_v4';

  constructor(private config: ConfigService) {}

  // ---------- Helpers ----------

  private getEmbeddings() {
    return new GoogleGenerativeAIEmbeddings({
      model: 'gemini-embedding-001',
      apiKey: this.config.get<string>('GOOGLE_API_KEY'),
    });
  }

  private getLlm() {
    return new ChatGoogleGenerativeAI({
      model: 'gemini-2.5-flash',
      temperature: 0,
      apiKey: this.config.get<string>('GOOGLE_API_KEY'),
    });
  }

  private chromaConfig() {
  return {
    collectionName: this.collectionName,
    index: new ChromaClient({ host: 'localhost', port: 8000, ssl: false }),
    collectionMetadata: { 'hnsw:space': 'cosine' },
  };
}

  // ---------- Step 1: Load documents ----------

  async loadDocuments(docsPath = 'docs'): Promise<Document[]> {
    this.logger.log(`Loading documents from ${docsPath}...`);

    if (!fs.existsSync(docsPath)) {
      throw new Error(
        `The directory ${docsPath} does not exist. Please create it and add your company files.`,
      );
    }

    const files = fs.readdirSync(docsPath).filter((f) => f.endsWith('.txt'));

    if (files.length === 0) {
      throw new Error(
        `No .txt files found in ${docsPath}. Please add your company documents.`,
      );
    }

    const documents = files.map((file) => {
      const filePath = path.join(docsPath, file);
      return new Document({
        pageContent: fs.readFileSync(filePath, 'utf-8'),
        metadata: { source: filePath },
      });
    });

    documents.slice(0, 2).forEach((doc, i) => {
      this.logger.log(`Document ${i + 1}:`);
      this.logger.log(`  Source: ${doc.metadata.source}`);
      this.logger.log(`  Content length: ${doc.pageContent.length} characters`);
      this.logger.log(`  Content preview: ${doc.pageContent.slice(0, 100)}...`);
    });

    return documents;
  }

  // ---------- Step 2: Split into chunks ----------

  async splitDocuments(
    documents: Document[],
    chunkSize = 1000,
    chunkOverlap = 0,
  ): Promise<Document[]> {
    this.logger.log('Splitting documents into chunks...');

    const splitter = new CharacterTextSplitter({ chunkSize, chunkOverlap });
    const chunks = (await splitter.splitDocuments(documents)).filter(
    (c) => c.pageContent.trim().length > 0,
    );

    chunks.slice(0, 5).forEach((chunk, i) => {
      this.logger.log(`--- Chunk ${i + 1} ---`);
      this.logger.log(`Source: ${chunk.metadata.source}`);
      this.logger.log(`Length: ${chunk.pageContent.length} characters`);
    });

    if (chunks.length > 5) {
      this.logger.log(`... and ${chunks.length - 5} more chunks`);
    }

    return chunks;
  }

  // ---------- Step 3: Create vector store ----------

async createVectorStore(chunks: Document[]) {
  this.logger.log('Creating embeddings and storing in ChromaDB...');

  const embeddings = this.getEmbeddings();
  const store = new Chroma(embeddings, this.chromaConfig());
  await store.ensureCollection();

  // find the real vector size once
  const expected = (await embeddings.embedQuery('dimension check')).length;
  this.logger.log(`Embedding dimension: ${expected}`);

  const batchSize = 50;
  let stored = 0;
  let skipped = 0;

  for (let i = 0; i < chunks.length; i += batchSize) {
    const batch = chunks.slice(i, i + batchSize);
    const vectors = await embeddings.embedDocuments(
      batch.map((c) => c.pageContent),
    );

    if (vectors.length !== batch.length) {
      this.logger.warn(
        `Batch at ${i}: got ${vectors.length} vectors for ${batch.length} chunks, skipping batch`,
      );
      skipped += batch.length;
      continue;
    }

    const goodDocs: Document[] = [];
    const goodVectors: number[][] = [];

    vectors.forEach((v, idx) => {
      if (v.length === expected) {
        goodVectors.push(v);
        goodDocs.push(batch[idx]);
      } else {
        skipped++;
        this.logger.warn(
          `Skipping chunk ${i + idx} (vector length ${v.length}, expected ${expected}) from ${batch[idx].metadata.source}`,
        );
      }
    });

    if (goodVectors.length > 0) {
      await store.addVectors(goodVectors, goodDocs);
      stored += goodVectors.length;
    }

    this.logger.log(
      `Processed ${Math.min(i + batchSize, chunks.length)} / ${chunks.length} (stored ${stored}, skipped ${skipped})`,
    );
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }

  this.logger.log(`Vector store created. Stored ${stored}, skipped ${skipped}.`);
  return store;
}

  // ---------- Main ingestion pipeline ----------

  async ingest() {
    this.logger.log('=== RAG Document Ingestion Pipeline ===');

    // Check if the collection already has data
    const existing = new Chroma(this.getEmbeddings(), this.chromaConfig());
    await existing.ensureCollection();
    const count = await existing.collection!.count();

    if (count > 0) {
      this.logger.log(`✅ Vector store already exists with ${count} chunks.`);
      return { status: 'already_exists', count };
    }

    const documents = await this.loadDocuments(
      path.join(process.cwd(), 'docs'),
    );
    console.log(`Loaded ${documents.length} documents from the docs directory.`);
    const chunks = await this.splitDocuments(documents);
    await this.createVectorStore(chunks);

    this.logger.log('✅ Ingestion complete!');
    return { status: 'ingested', chunks: chunks.length };
  }

  // ---------- Search only (retrieval) ----------

  async search(query: string, k = 3) {
    const store = new Chroma(this.getEmbeddings(), this.chromaConfig());
    const results = await store.similaritySearch(query, k);

    return results.map((d) => ({
      content: d.pageContent,
      source: d.metadata.source,
    }));
  }

  // ---------- Full RAG: retrieve + generate with Gemini ----------

  // async ask(question: string, k = 3) {
  //   const store = new Chroma(this.getEmbeddings(), this.chromaConfig());
  //   const docs = await store.similaritySearch(question, k);
  //   const context = docs.map((d) => d.pageContent).join('\n\n');

  //   const res = await this.getLlm().invoke([
  //     [
  //       'system',
  //       "Answer using only the provided context. If the answer is not in the context, say you don't know.",
  //     ],
  //     ['human', `Context:\n${context}\n\nQuestion: ${question}`],
  //   ]);

  //   return {
  //     answer: res.content,
  //     sources: docs.map((d) => d.metadata.source),
  //   };
  // }

  async ask(question: string, k = 3, maxDistance = 0.6) {
    const store = new Chroma(this.getEmbeddings(), this.chromaConfig());
    const results = await store.similaritySearchWithScore(question, k);
    const docs = results
      .filter(([, distance]) => distance <= maxDistance)
      .map(([doc]) => doc);

    if (docs.length === 0) {
      return { answer: "I don't know. Nothing relevant was found in the documents.", sources: [] };
    }

    const context = docs.map((d) => d.pageContent).join('\n\n');

    const res = await this.getLlm().invoke([
      [
        'system',
        "Answer using only the provided context. If the answer is not in the context, say you don't know.",
      ],
      ['human', `Context:\n${context}\n\nQuestion: ${question}`],
    ]);

    return {
      answer: res.content,
      sources: docs.map((d) => d.metadata.source),
    };
  }
}
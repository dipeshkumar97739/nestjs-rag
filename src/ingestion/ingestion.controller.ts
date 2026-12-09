import { Body, Controller, Delete, Get, Post, Query } from '@nestjs/common';
import { IngestionService } from './ingestion_qdrant.service';

@Controller('rag')
export class IngestionController {
  constructor(private readonly ingestionService: IngestionService) {}
  
  @Get('check')
  welcome() {
    return "Welcome to the RAG API!";
  }

  @Post('ingest')
  ingest(@Body() body: { reset?: boolean }) {
    return this.ingestionService.ingest(body?.reset ?? false);
  }

  // for Chroma
  // @Get('search')
  // search(@Query('q') q: string) {
  //   return this.ingestionService.search(q);
  // }

  // @Get('ask')
  // ask(@Query('q') q: string, @Query('maxDistance') maxDistance?: string) {
  //   return this.ingestionService.ask(
  //     q,
  //     3,
  //     maxDistance ? Number(maxDistance) : 0.3,
  //   );
  // }

  @Get('search')
  search(@Query('q') q: string, @Query('minScore') minScore?: string) {
    return this.ingestionService.search(q, 3, minScore ? Number(minScore) : 0.5);
  }

  @Get('ask')
  ask(@Query('q') q: string, @Query('minScore') minScore?: string) {
    return this.ingestionService.ask(q, 3, minScore ? Number(minScore) : 0.5);
  }

  @Post('chat')
  chat(@Body() body: { sessionId: string; question: string; minScore?: number }) {
    return this.ingestionService.chat(
      body.sessionId ?? 'default',
      body.question,
      4,
      body.minScore ?? 0.5,
    );
  }

  @Delete('chat')
  clear(@Query('sessionId') sessionId: string) {
    return this.ingestionService.clearHistory(sessionId ?? 'default');
  }

}
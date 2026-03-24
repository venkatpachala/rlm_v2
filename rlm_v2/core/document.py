from dataclasses import dataclass, field
from typing import Optional
import textwrap

@dataclass
class Document:
    content:str
    name: str="document"
    parent_name= Optional[str]=None
    depth: int=0

    @property
    def word_count(self) -> int:
        """
        Appriximate token count.
        Read prodcution: tiktoken.encode(self.content)
        Approximation: 1 token=0.75 words
        """
        return len(self.content.split())
    
    def __len__(self)-> int:
        return self.word_count
    
    def fits_in_window(self,context_window: int)-> bool:
        """
        The key check: can the LLM process this chunk directly?
        If True  -> call M(this) directly, no recursion needed
        If False -> must split and recurse
        """

        return self.word_count_count <=context_window
    
    def peek(self, start_word: int=0, end_word: int=100)-> str:
        words=self.content_split()
        sliced=words[start_word:end_word]
        return " ".join(sliced)

    def slice(self,start_word: int, end_word: int)-> "Document":
        """
        Create a sub-document from a word range.
        This is what split() calls internally each chunk is a Document.
 
        The new Document carries forward:
        -> depth (for recursion tree logging)
        -> parent_name (for tracing which document it came from)

        """
        words=self.content.split()
        sliced_words=words[start_word:end_word]
        return Document(
            content=" ".join(sliced_words),
            name=f"{self.name}[{start_word}:{end_word}]",
            parent_name=self.name,
            depth=self.depth +1,
        )
    
    def split(self,k:int)-> list["Document"]:
        """
        Split this document into k roughly equal chunks.
 
        This is DETERMINISTIC same k always produces the same chunks.
 
        Why deterministic splitting matters:
        -> Non-deterministic splitting (by semantic boundaries) would require
          the LLM to read the whole document first — defeating the purpose.
        -> Word-boundary splitting is cheap and reproducible.
        """
        if k<1:
            raise ValueError(f"Cannot Split into {k} chunks must be atleast >=1")
        
        words=self.content.split()
        total_word=len(words)

        if k==1:
            return [self]
        
        chunk_size=max(1, total_word // k)
        chunks=[]

        for i in range(k):
            start=i * chunk_size
            end=start+chunk_size if i<k -1 else total_word
            chunk_words=words[start:end]
            chunk = Document(
                content=" ".join(chunk_words),
                name=f"{self.name}[chunk_{i+1}/{k}]",
                parent_name=self.name,
                depth=self.depth + 1,
            )
            chunks.append(chunk)
 
        return chunks
    
    def preview(self,words: int=50) -> str:
        """Short preview for logging."""

        p=self.peek(0,words)
        if self.word_counts>words:
            p+="..."
        return p
    
    def __repr__(self)->str:
        return f"Document(name='{self.name}', words={self.word_count})"


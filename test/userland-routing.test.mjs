// Host-only routing contract. Not Atto guest or package availability evidence.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const catalog=JSON.parse(readFileSync(new URL('../integration/userland-routing.v1.json',import.meta.url),'utf8'));
const required={tensor:'atto-lang/atto-tensor',autograd:'atto-lang/atto-autograd',ml:'atto-lang/atto-ml',pytorch:'atto-lang/atto-pytorch',tensorflow:'atto-lang/atto-tensorflow',jax:'atto-lang/atto-jax',data_science:'atto-lang/atto-data-science',conformance:'atto-lang/atto-ml-conformance'};
const facades=['pytorch','tensorflow','jax'];
function check(c){
 assert.equal(c.schema,'atto.ml.userland-routing.v1');
 assert.equal(c.status,'PROPOSED_NOT_IMPLEMENTED');
 assert.equal(c.guestExecution,'NOT_EXECUTED');
 assert.deepEqual(Object.keys(c).sort(),['deferred','guestExecution','overlap','packages','schema','status']);
 const byId=new Map(), repos=new Set(), owner=new Map();
 for(const p of c.packages){
  assert.equal(required[p.id],p.repo);
  assert.ok(!byId.has(p.id)&&!repos.has(p.repo),'duplicate package');
  byId.set(p.id,p);repos.add(p.repo);
  assert.equal(p.state,facades.includes(p.id)?'proposed':'existing');
  assert.ok(Array.isArray(p.requires)&&new Set(p.requires).size===p.requires.length);
  assert.ok(Array.isArray(p.owns)&&p.owns.length>0);
  for(const role of p.owns){assert.ok(!owner.has(role),'duplicate semantic owner: '+role);owner.set(role,p.id);}
 }
 assert.deepEqual([...byId.keys()].sort(),Object.keys(required).sort());
 const visited=new Set(), active=new Set();
 function visit(id){
  assert.ok(byId.has(id),'unknown dependency: '+id);
  assert.ok(!active.has(id),'dependency cycle: '+id);
  if(visited.has(id))return;
  active.add(id);
  for(const dep of byId.get(id).requires){
   assert.notEqual(dep,'conformance','test evidence must not be a production dependency');
   visit(dep);
  }
  active.delete(id);visited.add(id);
 }
 for(const id of byId.keys())visit(id);
 for(const id of facades){
  const p=byId.get(id);
  assert.deepEqual([...p.requires].sort(),['autograd','ml','tensor']);
  assert.match(p.legacy,/^ores-llm\/ores-(pytorch|tensorflow|jax)\.atto$/);
  assert.equal(p.legacy,'ores-llm/ores-'+id+'.atto');
 }
 for(const [role,id] of Object.entries({tensor_storage:'tensor',shape_stride:'tensor',views:'tensor',derivative_rules:'autograd',gradient_tape:'autograd',optimizer_math:'ml',neural_layers:'ml',backend_receipts:'conformance'}))assert.equal(owner.get(role),id);
 const legacy=new Set();
 for(const x of c.overlap){assert.ok(byId.has(x.canonical));assert.match(x.legacy,/^ores-llm\//);assert.ok(!legacy.has(x.legacy));legacy.add(x.legacy);}
 assert.ok(c.deferred.every(x=>/^atto-[a-z-]+$/.test(x)&&!repos.has('atto-lang/'+x)));
}
test('all proposed facade routes share one acyclic tensor/autograd/ML foundation',()=>check(catalog));
test('independent guards reject cycle, duplicate math, missing shared dependency, and evidence escalation',()=>{
 for(const mutate of [
  c=>c.packages[0].requires.push('pytorch'),
  c=>c.packages.find(p=>p.id==='jax').owns.push('tensor_storage'),
  c=>c.packages.find(p=>p.id==='tensorflow').requires.pop(),
  c=>c.packages.find(p=>p.id==='ml').requires.push('conformance'),
  c=>c.packages.find(p=>p.id==='ml').requires.push('unknown'),
  c=>c.packages.find(p=>p.id==='pytorch').state='existing',
  c=>c.guestExecution='PASSED',
  c=>c.packages.push(structuredClone(c.packages[0])),
  c=>c.packages.find(p=>p.id==='jax').legacy='ores-llm/ores-pytorch.atto',
 ]){const changed=structuredClone(catalog);mutate(changed);assert.throws(()=>check(changed));}
});

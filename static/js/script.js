// small UI nicety: focus first input
document.addEventListener('DOMContentLoaded', function(){
  const firstInput = document.querySelector('input[name]');
  if(firstInput) firstInput.focus();
});